#########################################################################
##   This file is part of the auto_LiRPA library, a core part of the   ##
##   α,β-CROWN (alpha-beta-CROWN) neural network verifier developed    ##
##   by the α,β-CROWN Team                                             ##
##                                                                     ##
##   Copyright (C) 2020-2026 The α,β-CROWN Team                        ##
##   Team leaders:                                                     ##
##          Faculty:   Huan Zhang <huan@huan-zhang.com> (UIUC)         ##
##          Student:   Xiangru Zhong <xiangru4@illinois.edu> (UIUC)    ##
##                                                                     ##
##   See CONTRIBUTORS for all current and past developers in the team. ##
##                                                                     ##
##     This program is licensed under the BSD 3-Clause License,        ##
##        contained in the LICENSE file in the repository root.       ##
##                                                                     ##
#########################################################################
"""Run one SDP-CROWN call in place of the alpha-CROWN loop of `_get_optimized_bounds`.

`optimize` leaves the multipliers, constraints and ellipsoids on the activation nodes and the
tightened intervals on the preactivation nodes; the bound itself comes from the ordinary backward
pass (`SDPActivation.sdp_bound_backward`). A fresh call bounds the intermediate layers in depth
order and then the final objective. A continuing call (sdp_continue) only advances the final
objective from the state an earlier call left on the nodes.
"""

import math
import time
from contextlib import contextmanager
from dataclasses import fields, replace
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import Tensor

from ..utils import logger, reduction_sum
from .theorem import general as theorem
from .activation import (
    FIXED_MULTIPLIERS, STATE_FIELDS, alpha_pair, anchored_line, clear_split_state,
    split_group)
from .domain.layer import LayerAssembler
from .theorem.form import EllipsoidForm, restore_form
from .settings import DTYPE, SDPSettings
from .constraints.layer import PAIR_FIELDS
from .problem import (
    ActivationConstraints, LayerDomain, SDPLayer, SDPProblem, LayerMultipliers, cast_problem,
    patch_objectives, plan_patches)
from .graph import output_head, segments
from .domain.input_set import outward_box_cast, root_domain
from .optimize.split_pdhg import SplitBoundProblem, SplitBoundSession, choose_split_balance
from .optimize.adam import AdamBoundSession

# The optimizer works in float32 throughout.


def _assemble(net, final_name, C, layers):
    """The problem of `layers` with the input set and the output head, in float32.

    Returns `(problem, coefficient)`, the coefficient `[spec, batch, n]` on the last
    activation.
    """
    root = net[net.root_names[0]]
    # The output head: the coefficient C W on the last activation and the
    # constant C b, by the head's own nodes (graph.output_head).
    coefficient, bias = output_head(net, final_name, C, layers[-1].name)
    center, radius, norm = root_domain(
        root.perturbation, root.value, dtype=DTYPE)
    problem = SDPProblem(tuple(layers), center.flatten(1), radius, norm, bias)
    # Links and any constraint tensor not yet in float32.
    problem, coefficient, _ = cast_problem(
        problem, coefficient, {}, DTYPE)
    return problem, coefficient


def start_problem(net, final_name, C, assembler, intervals, *, plane_count=0):
    """The problem a cold optimization starts from: a lower bound of `C y`.

    `C` is `[batch, spec, out]`. `assembler` (domain.layer.LayerAssembler) builds the layers
    on `intervals`, `{activation name: (lower, upper)}`, with `plane_count` extra lines per
    neuron. Returns `(problem, coefficient)`, the coefficient `[spec, batch, n]` on the output
    of the last activation.
    """
    spec = C.shape[1]
    layers = [assembler.layer(k, intervals, spec, start=final_name, plane_count=plane_count)
              for k in range(len(assembler.activations))]
    return _assemble(net, final_name, C, layers)


def continued_problem(net, final_name, C, basis, intervals):
    """The problem of a call that continues from the constraints and ellipsoids on the nodes.

    `basis` (from `load_split_state`) holds on the intervals of the earlier call, so the
    current `intervals` must lie inside them. Only the links and the output head are read from
    the graph.
    """
    layers = [
        SDPLayer(name=node.name, link=link, constraints=None, domain=None,
                 split_layer_name=node.inputs[0].name)
        for node, link in zip(net.get_enabled_alpha_activations(), segments(net))]
    problem, coefficient = _assemble(net, final_name, C, layers)
    problem = restore_basis(
        problem, coefficient, basis, intervals, net[net.root_names[0]])
    return problem, coefficient


# ----------------------------------------------------------------------
# Reading and writing what is stored on the nodes
# ----------------------------------------------------------------------
# A *basis* record is the constraint data of one layer, `{field: tensor [spec, batch, ...]}`:
# centre, ellipsoids, sectors, quadratic bounds (`bounds_*`), the interval they hold on and, on
# the first layer, the input set (layout in activation.py). Stored names of the domain and sector
# fields:
DOMAIN_FIELDS = {'zhat': 'zhat', 'd': 'd'}
SECTOR_RECORD_FIELDS = {'sector_Z_tilde': 'Z_tilde', 'sector_values': 'sigma_Z',
                        'sector_A_lower': 'A_lower',
                        'sector_A_upper': 'A_upper',
                        'sector_value_error': 'sigma_error'}


def store_split_state(net, start, side, states, basis):
    """Leave the multipliers and basis records of one bound side on the nodes, replacing old ones.

    `states` is `{activation name: LayerMultipliers}` with tensors `[spec, batch, ...]`;
    `basis` comes from `export_basis`.
    """
    clear_split_state(net, start, sides=(side,))
    for name, state in states.items():
        for field in STATE_FIELDS:
            value = getattr(state, field)
            if value is not None:
                group = split_group(net[name], f'split_{side}_{field}')
                group[start] = value.detach().unsqueeze(0)
    for name, record in basis.items():
        for field, value in record.items():
            group = split_group(net[name], f'basis_{side}_{field}')
            group[start] = value.detach().unsqueeze(0)


def store_split_rows(net, start, side, rows, count, states, basis, select,
                     pixels=None, pixel_count=None):
    """Store the rows of one job for one start node and bound side.

    `select` picks the entries of `states` and `basis` for neurons `rows` of the `count`
    of the layer; the multipliers are stored as `[1, count, batch, ...]`. A basis field is stored
    only as often as it differs: per pixel, `[1, pixel_count, batch, ...]`, for jobs on patches,
    and once, `[1, 1, batch, ...]`, for a broadcast field until a later job brings another value.
    """
    def stored(groups, shape, value):
        # The stored tensor of `shape`, created if missing or of another shape; rows stored
        # earlier are kept (in the dtype of `value`).
        full = groups.get(start)
        if not isinstance(full, Tensor) or full.shape != shape:
            full = groups[start] = value.new_zeros(shape)
        elif full.dtype != value.dtype:
            full = groups[start] = full.to(value.dtype)
        return full

    def write(name, group, value):
        value = value.detach().index_select(0, select)
        groups = split_group(net[name], group)
        full = groups.get(start)
        shape = (1, count, *value.shape[1:])
        if isinstance(full, Tensor) and full.shape[:2] == (1, 1) and full.shape[2:] == shape[2:]:
            # Stored once so far: write it out per row.
            groups[start] = full.expand(shape).clone()
        stored(groups, shape, value)[0, rows] = value

    def write_shared(name, group, value):
        groups = split_group(net[name], group)
        full = groups.get(start)
        value = value.detach()
        if not isinstance(full, Tensor) or full.shape[2:] != value.shape[1:]:
            # The first value: stored once.
            groups[start] = value[:1].unsqueeze(0).clone()
        elif not (full.shape[:2] == (1, 1) and full.dtype == value.dtype
                  and torch.equal(full[0, 0], value[0])):
            write(name, group, value)

    def write_pixels(name, group, value):
        groups = split_group(net[name], group)
        stored(groups, (1, pixel_count, *value.shape[1:]), value)[0, pixels] = value.detach()

    for name, state in states.items():
        for field in STATE_FIELDS:
            if getattr(state, field) is not None:
                write(name, f'split_{side}_{field}', getattr(state, field))
    for name, record in basis.items():
        for field, value in record.items():
            group = f'basis_{side}_{field}'
            if pixels is not None:
                write_pixels(name, group, value)
            elif value.stride(0) == 0:
                write_shared(name, group, value)
            else:
                write(name, group, value)


def load_split_state(net, start):
    """Read what the nodes hold for one start node.

    Returns `(states, bases)`, each `[side][activation name]`. A side with nothing stored, or
    moved away by the BaB domain queue (it leaves a placeholder), is absent.
    """
    states, bases = {}, {}
    for node in net.get_enabled_alpha_activations():
        for name, group in getattr(node, 'sdp_split', {}).items():
            value = group.get(start)
            if not isinstance(value, Tensor):
                continue
            kind, side, field = name.split('_', 2)
            target = states if kind == 'split' else bases
            target.setdefault(side, {}).setdefault(node.name, {})[field] = value[0]
    states = {
        side: {name: LayerMultipliers(**values)
               for name, values in layers.items()}
        for side, layers in states.items()}
    return states, bases


def export_basis(problem, coefficient, boxes, root):
    """The constraint data of a problem as basis records `{activation name: {field: tensor}}`.

    Tensors are `[spec, batch, ...]`, the leading shape of `coefficient`; `boxes` are the
    intervals the constraints hold on. `root` adds the input set to the first record (None leaves
    it out: no call continues from a job on patches).
    """
    leading = coefficient.shape[:2]

    def expand(value, tail):
        return torch.broadcast_to(
            value, (*leading, *value.shape[-tail:])).detach()

    result = {}
    for layer in problem.layers:
        record = {key: expand(getattr(layer.domain, field), 1 if key == 'zhat' else 2)
                  for key, field in DOMAIN_FIELDS.items()
                  if getattr(layer.domain, field) is not None}
        sectors = layer.constraints.sectors
        if sectors is not None:
            record.update({key: expand(getattr(sectors, field), 2)
                           for key, field in SECTOR_RECORD_FIELDS.items()
                           if getattr(sectors, field) is not None})
        record.update({
            'bounds_' + name: expand(value, 2)
            for name, value in layer.constraints.quadratic_bounds._asdict().items()
            if value is not None})
        record.update(lower=expand(boxes[layer.name][0], 1),
                      upper=expand(boxes[layer.name][1], 1))
        record.update(layer.form.export(expand, leading))
        result[layer.name] = record
    if root is None:
        return result
    # The input set the constraints were derived for (not the outward-rounded
    # set the iterations work with). A continuing call must lie inside it.
    center, radius, norm = root_domain(root.perturbation, root.value, torch.float64)
    record = result[problem.layers[0].name]
    record['root_center'] = expand(center.flatten(1), 1)
    radius = (torch.broadcast_to(radius, leading)[..., None] if norm == 2
              else expand(radius, 1))
    record['root_radius'] = radius.detach()
    record['root_norm'] = torch.full(
        (*leading, 1), norm, device=center.device, dtype=center.dtype)
    return result


def restore_basis(problem, coefficient, records, boxes, root):
    """Put basis records into the layers of `problem`: the inverse of `export_basis`.

    Raises ValueError unless the current input set and the intervals `boxes` lie inside those the
    records were stored with, so that the stored constraints still hold.
    """
    if set(records) != {layer.name for layer in problem.layers}:
        raise ValueError('Split warm basis does not match the current activation graph.')
    leading = coefficient.shape[:2]

    def get(record, key):
        value = record[key].to(device=coefficient.device)
        if value.shape[:2] != leading:
            raise ValueError(f'Split warm basis {key} has mismatched spec/domain axes.')
        return value

    first = records[problem.layers[0].name]
    center, radius, norm = root_domain(root.perturbation, root.value, torch.float64)
    stored_center = get(first, 'root_center')
    stored_radius = get(first, 'root_radius')
    if not bool((get(first, 'root_norm') == norm).all()):
        raise ValueError('Split warm basis input norm changed.')
    delta = center.flatten(1)[None] - stored_center
    if norm == 2:
        contained = delta.norm(dim=-1) + radius <= stored_radius[..., 0]
    else:
        contained = delta.abs() + radius[None] <= stored_radius
    if not bool(contained.all()):
        raise ValueError(
            'The input domain is not contained in the domain of the stored state.')

    layers = []
    for layer in problem.layers:
        record = records[layer.name]
        lower, upper = boxes[layer.name]
        if (bool((lower[None] < get(record, 'lower')).any())
                or bool((upper[None] > get(record, 'upper')).any())):
            excess = torch.maximum(get(record, 'lower') - lower[None],
                                   upper[None] - get(record, 'upper')).max()
            raise ValueError(
                f'{layer.name}: the intervals exceed those of the stored '
                f'state (by up to {float(excess):.3e}).')

        def stored(key):
            return get(record, key).to(coefficient) if key in record else None

        bounds = {
            name: (get(record, 'bounds_' + name).to(coefficient)
                   if 'bounds_' + name in record else None)
            for name in theorem.QuadraticBounds._fields}
        if any(bounds[key] is None for key in PAIR_FIELDS):
            raise ValueError('Incomplete transported quadratic bounds.')
        sectors = None
        if 'sector_Z_tilde' in record:
            sectors = theorem.Sectors(**{
                field: stored(key) for key, field in SECTOR_RECORD_FIELDS.items()})
        layers.append(replace(
            layer,
            constraints=ActivationConstraints(theorem.QuadraticBounds(**bounds), sectors),
            domain=LayerDomain(**{field: stored(key) for key, field in DOMAIN_FIELDS.items()}),
            form=restore_form(lambda key: get(record, key) if key in record else None)))
    return replace(problem, layers=tuple(layers))


class SplitOptimization(NamedTuple):
    """What one optimization returns; the multipliers and constraints stay on the nodes."""
    # The optimizer's own lower bound, [batch, spec] (of -C y for an upper bound); used only to
    # choose between optimization phases, never returned as a bound.
    lower: Tensor
    # {node name: (lower, upper)} the evaluation pass takes as they are (`interm_bounds`).
    fixed: dict
    # {node name: (lower, upper)} of the layers bounded in this call: the evaluation pass
    # recomputes them from the multipliers and keeps the tighter interval (`reference_bounds`).
    reference: dict


def neuron_objectives(problem, coefficient, depth, ids, layers=None):
    """The problem of bounding neurons of the intermediate layer `depth`.

    `ids` are objective numbers: `i` is `+z_i` (a lower bound of neuron `i`) and `n + i`
    is `-z_i` (minus its upper bound). Returns `(problem, coefficient)` with one row per id.
    Unless `layers` gives them, the earlier layers take the CROWN lines averaged over the final
    objectives (a convex combination of valid bounds is valid); sectors and ellipsoids must be the
    same for all objectives.
    """
    link = problem.layers[depth].link
    width = problem.layers[depth].domain.zhat.shape[-1]
    count, batch = coefficient.shape[:2]
    c = coefficient.new_zeros(len(ids), batch, width)
    rows = torch.arange(len(ids), device=c.device)
    ids = torch.as_tensor(ids, device=c.device)
    c[rows, :, ids % width] = (2 * (ids < width).to(c) - 1)[:, None]

    def reduce(value, tail, average=False):
        # [count or 1, batch, ...] -> [len(ids), batch, ...]
        if value is None:
            return None
        full = torch.broadcast_to(value, (count, batch, *value.shape[-tail:]))
        if average and layers is None:
            value = full.mean(0, keepdim=True)
        else:
            if not torch.equal(full, full[:1].expand_as(full)):
                raise NotImplementedError(
                    'Neuron objectives need sectors and ellipsoids that are the same for '
                    'every specification.')
            value = full[:1]
        return value.expand(len(ids), *value.shape[1:]).clone()

    prefix = []
    for layer in (problem.layers[:depth] if layers is None else layers):
        quadratic_bounds = layer.constraints.quadratic_bounds
        quadratic_bounds = type(quadratic_bounds)(**{
            name: reduce(value, 2, name in PAIR_FIELDS or name == 'crown_weight')
            for name, value in quadratic_bounds._asdict().items()})
        sectors = layer.constraints.sectors
        if sectors is not None:
            sectors = type(sectors)(*(reduce(value, 2) for value in sectors))
        prefix.append(replace(
            layer, constraints=ActivationConstraints(quadratic_bounds, sectors),
            domain=replace(layer.domain, zhat=reduce(layer.domain.zhat, 1),
                           d=reduce(layer.domain.d, 2))))
    # The link in front of layer `depth` takes the place of the output head.
    return (replace(problem, layers=tuple(prefix),
                    output_bias=link.bias_contribution(c)),
            link.apply(c))


def optimize(net, x=None, C=None, bound_side='lower', final_node_name=None,
             interm_bounds=None, reference_bounds=None, cutter=None,
             forward=False):
    """Optimize the SDP-CROWN multipliers for one bound of one node.

    Called by `_get_optimized_bounds` instead of its alpha-CROWN loop. The multipliers,
    constraints and ellipsoids are left on the nodes, where the evaluation pass reads them.

    Args:
        net: The BoundedModule.
        x: The input, as for `compute_bounds`.
        C: The specification matrix, `[batch, spec, out]`.
        bound_side: `'lower'` or `'upper'`.
        final_node_name: The node to bound (default: the output).
        interm_bounds: `{node name: (lower, upper)}` intervals already known. In a continuing
            call these are all preactivation intervals and they stay fixed.
        reference_bounds: Intervals that may be used but not relied on.
        cutter, forward: Not supported; given only so that they are refused.

    Returns:
        `(fixed, tightened)`: the intervals to pass as `interm_bounds` (layers this call did
        not bound) and as `reference_bounds` (layers it bounded; the evaluation recomputes them
        from the stored multipliers and keeps the tighter interval).
    """
    result = solve_with_refinement(
        net, x=x, C=C, bound_side=bound_side, final_node_name=final_node_name,
        interm_bounds=interm_bounds, reference_bounds=reference_bounds,
        cutter=cutter, forward=forward)
    return result.fixed, result.reference


@torch.no_grad()
def solve_with_refinement(net, **arguments):
    """One optimization, followed by the alpha phase (`refine_with_alpha`) if asked for.

    The alpha phase follows a fresh call for a lower bound when `sdp_alpha_rounds > 0`. Returns a
    `SplitOptimization`.
    """
    opts = net.bound_opts['optimize_bound_args']
    rounds = int(opts.get('sdp_alpha_rounds', 0))
    if rounds < 0:
        raise ValueError('sdp_alpha_rounds must be nonnegative.')
    if (rounds and not opts.get('sdp_continue', False)
            and arguments.get('bound_side', 'lower') == 'lower'):
        return refine_with_alpha(net, solve, **arguments)
    return solve(net, **arguments)


@torch.no_grad()
def solve(net, x=None, C=None, bound_side='lower', final_node_name=None,
          interm_bounds=None, reference_bounds=None, **unsupported):
    """Run one optimization for one bound side and return a `SplitOptimization`.

    The arguments are those of `optimize`; `unsupported` holds `cutter` and
    `forward`, which must keep their defaults.
    """
    return _Solve(net, x, C, bound_side, final_node_name, interm_bounds,
                  reference_bounds, unsupported).run()


class _Solve:
    """One call of the optimizer: its settings, its state and its steps; `run` runs them.

    `self.intervals` is `{activation name: (lower, upper)}`, `[batch, n]`, the current
    preactivation intervals; a session is a PDHG (or Adam) run on a problem; a job is one batch of
    neuron objectives of an intermediate layer.
    """

    def __init__(self, net, x, C, bound_side, final_node_name, interm_bounds,
                 reference_bounds, unsupported):
        """Check that the call is supported and read the settings; nothing is computed here.

        `unsupported` holds the other keyword arguments of `_get_optimized_bounds`; only their
        defaults are accepted.
        """
        self.started = time.monotonic()
        self.net, self.x = net, x
        self.interm_bounds, self.reference_bounds = interm_bounds, reference_bounds
        self.opts = opts = net.bound_opts['optimize_bound_args']
        self.dtype = DTYPE

        # ---- What is supported.
        if unsupported.get('cutter') is not None:
            raise NotImplementedError('split-pdhg does not support cutting planes.')
        if unsupported.get('forward') or opts.get('apply_output_constraints_to'):
            raise NotImplementedError(
                'split-pdhg supports backward bounds without output constraints.')
        self.final_name = final_node_name or net.final_name
        self.root = root = net[net.root_names[0]]
        if root.perturbation.norm not in (2, math.inf):
            raise NotImplementedError(
                'split-pdhg supports L2 balls and L-infinity input boxes.')
        if C is None:
            size = math.prod(net[self.final_name].output_shape[1:])
            C = torch.eye(size, device=root.value.device, dtype=root.value.dtype
                          ).expand(root.value.shape[0], size, size)
        if not isinstance(C, Tensor) or C.ndim != 3:
            raise NotImplementedError(
                'split-pdhg requires dense [batch,spec,output] specifications.')
        if root.value.dtype != DTYPE or C.dtype != DTYPE:
            raise ValueError(
                'split-pdhg works in float32: the network inputs and the '
                'specification must be float32; convert the model and inputs '
                'before constructing the bounded graph.')
        if bound_side not in ('lower', 'upper'):
            raise ValueError(bound_side)
        self.C, self.bound_side = C, bound_side
        # A lower bound of -C y is minus an upper bound of C y.
        self.signed_C = C if bound_side == 'lower' else -C
        self.activations = net.get_enabled_alpha_activations()
        # Every activation provides its constraints (activation.SDPActivation).
        if any(not getattr(n, 'sdp_split_supported', lambda: False)()
               for n in self.activations):
            raise NotImplementedError(
                'split-pdhg supports relu/tanh/sigmoid/sin/gelu affine chains.')
        # The alpha phases and the lines of the neuron objectives replace pair 0, the CROWN lines;
        # ReLU has no such pair (its pair 0 is y >= z with the chord).
        self.smooth = all(n.sdp_crown_pair for n in self.activations)
        if not self.smooth and int(opts.get('sdp_alpha_rounds', 0)):
            raise NotImplementedError(
                'The alpha phases of split-pdhg are not defined for activations '
                'without a pair of CROWN lines (ReLU).')

        # ---- Kind of call.
        # continuing: start from what an earlier call left on the nodes; all intervals are given
        # and stay fixed.
        self.continuing = continuing = opts.get('sdp_continue', False)
        if continuing and any(n.inputs[0].name not in (interm_bounds or {})
                              for n in self.activations):
            raise ValueError(
                'A continuing split-pdhg call requires all activation input '
                'intervals in interm_bounds.')
        # recursive: a fresh call that bounds the intermediate layers itself.
        self.recursive = not continuing and not opts.get('fix_interm_bounds', True)
        # conv_mode patches: a convolutional layer is bounded on its receptive fields (problem.py).
        self.patches = net.bound_opts.get('conv_mode') == 'patches'

        # ---- Budgets.
        self.iterations = int(opts.get('sdp_iterations', 10000))
        self.intermediate_iterations = int(opts.get('sdp_intermediate_iterations', 2000))
        self.batch_size = int(opts.get('sdp_intermediate_batch_size', 64))
        # Drop the state of an intermediate layer once its interval is final (run_job). The verifier
        # sets this; a direct call keeps the states for the A matrices of those layers.
        self.drop_states = bool(opts.get('sdp_drop_intermediate_states', False))
        self.dropped_layers = set()
        # Domain, theorem and ellipsoids of the layers (settings.py).
        self.settings = SDPSettings.from_options(opts)
        # Split-PDHG or Adam (optimize/adam.py); in a recursive call Adam optimizes all layers
        # together for the final bound (AdamBoundSession.recursive) before the sweep evaluates them.
        self.adam = self.settings.optimizer == 'adam'
        self.Session = AdamBoundSession if self.adam else SplitBoundSession
        self.joint = None
        # With Adam a layer is one job (None): the joint loop keeps every job for its one backward
        # pass, so smaller jobs save no memory and only repeat the work of the layers in front.
        if self.adam:
            self.batch_size = None
        self.rebuild = self.settings.domain.rebuild
        self.ellipsoid_set = self.settings.domain.ellipsoid_set
        self.max_time = opts.get('max_time', float('inf'))

        # ---- Optional features.
        # The alternating alpha/PDHG phase of refine_with_alpha (a continuing call) passes
        # (rounds, alpha steps per round, learning rate).
        self.alpha_rounds, self.alpha_steps, self.alpha_lr = (
            opts.get('sdp_alpha_phase') or (0, 0, 0.)) if continuing else (0, 0, 0.)
        if self.adam and (self.alpha_rounds or int(opts.get('sdp_alpha_rounds', 0))):
            raise NotImplementedError('The alpha phases are part of split-PDHG, not of Adam.')
        # Spare constraint slots (constraints/layer.py): a fresh call reserves empty ones in the
        # state it stores, a continuing call refills them with constraints on its intervals.
        self.reserve_slots = bool(opts.get('sdp_reserve_slots', False))
        self.refresh_slots = bool(opts.get('sdp_refresh_slots', False))
        if self.reserve_slots and continuing:
            raise ValueError('Spare slots are reserved by a call that starts fresh.')
        if self.refresh_slots and not continuing:
            raise ValueError('Spare slots are refilled by a continuing call.')
        # Lines from alpha for the neuron objectives: optimized (the alpha phases) or as the nodes
        # hold them (smooth activations, layers on full layers).
        self.endpoint_alpha = self.recursive and int(opts.get('sdp_alpha_rounds', 0)) > 0
        self.endpoint_planes = self.recursive and self.smooth
        self.extra_planes = int(opts.get('sdp_linear_bounds', 0))

        if (min(self.iterations, self.intermediate_iterations) < 0
                or self.batch_size is not None and self.batch_size < 1):
            raise ValueError('Invalid split-pdhg iteration/batch settings.')
        if self.extra_planes < 0:
            raise ValueError('sdp_linear_bounds must be nonnegative.')

        # ---- Options of every PDHG session.
        # Anderson acceleration after every block of a fresh call; less often in a branch-and-bound
        # child, whose few hundred iterations pay for every trial block.
        pdhg = self.settings.split_pdhg
        self.session_options = dict(
            balance=pdhg.initial_balance,
            acceleration_interval=pdhg.acceleration_interval if continuing else 1)
        if self.adam:
            self.session_options['adam'] = self.settings.adam
        # The layer builder of a fresh call, its generator sets (None if not needed) and, with
        # `rebuild`, the layers last rebuilt as (depth, layers).
        self.assembler = None
        self.generator = None
        self.rebuilt = (None, ())

        # ---- Records for net.sdp_split_diagnostics.
        self.balance_probes = {}
        self.trace = []
        self.geometry_updates, self.adaptive_updates = [], []
        self.plane_updates, self.plane_intervals = [], {}
        self.endpoint_alpha_updates = []
        self.slot_updates = None

    # ------------------------------------------------------------------
    # The sequence
    # ------------------------------------------------------------------
    def run(self):
        """The whole call, steps 1 to 6 below; returns a `SplitOptimization`."""
        # 1. What the nodes hold (continuing calls only; a fresh call replaces it).
        warm = self.load_stored_state()

        # 2. Intervals and CROWN lines, then the problem.
        self.starting_point()
        problem, coefficient = self.initial_problem()
        if self.opts.get('enable_beta_crown'):
            # Split constraints of branch and bound, with their multipliers.
            if self.recursive:
                raise NotImplementedError(
                    'Explicit beta currently requires fixed supplied '
                    'intermediate bounds.')
            from .constraints.layer import capture_beta
            problem, warm = capture_beta(self.net, problem, coefficient, warm)
        if self.refresh_slots:
            problem, warm = self.refill_slots(problem, coefficient, warm)
        self.problem, self.coefficient = problem, coefficient

        # 3. The session of the final objective.
        self.final = self.Session(
            problem, coefficient, warm, **self.session_options)

        # 4. Bound the intermediate layers (root), then advance the final
        #    objective on the tightened intervals.
        self.plan_jobs()
        self.setup_seconds = time.monotonic() - self.started
        self.bounded_layers = set()
        if self.adam and self.recursive:
            # All layers together for the final bound; the sweep below then
            # evaluates and stores what this leaves, without further steps.
            self.joint = AdamBoundSession.recursive(self)
            self.joint.advance(self.iterations, max_time=self.remaining(), return_result=False)
            self.joint.hand_over()
            self.trace.append(dict(round='joint-adam', **self.joint.record))
        result = self.sweep()
        self.trace.append(dict(
            round=0, minimum=float(result.lower.min()),
            seconds=time.monotonic() - self.started))

        # 5. Alternate PDHG with steps on alpha, if asked for.
        alpha_updates = None
        if self.alpha_rounds and self.remaining() > 0:
            selected, result, alpha_updates = self.alternate_alpha(
                self.final, self.iterations, rounds=self.alpha_rounds,
                alpha_steps=self.alpha_steps, lr=self.alpha_lr,
                start=self.final_name, C=self.signed_C,
                interm_bounds=self.interm_bounds)
            # No PDHG step follows the selection: what is stored below is
            # this matching pair of problem and multipliers.
            self.final.split.problem = selected
            self.final.step = result.iterations
            self.trace.append(dict(
                round='alpha-pdhg', minimum=float(result.lower.min()),
                seconds=time.monotonic() - self.started))

        # 6. Leave everything on the nodes.
        return self.publish(result, warm, alpha_updates)

    # ------------------------------------------------------------------
    # Steps of the sequence
    # ------------------------------------------------------------------
    def remaining(self):
        """Seconds left of `max_time`."""
        return max(0., self.max_time - (time.monotonic() - self.started))

    def load_stored_state(self):
        """Read what an earlier call left on the nodes; returns the multipliers of this side.

        Sets `self.basis` (None for a fresh call). Constraints and ellipsoids hold for either
        bound side, so the basis of the other side serves if this side has none; multipliers
        belong to one side.
        """
        states, bases = (load_split_state(self.net, self.final_name)
                         if self.continuing else ({}, {}))
        self.basis = bases.get(self.bound_side)
        if self.basis:
            # The step balance the earlier call for this side ended with is stored with its
            # constraints.
            stored = next(iter(self.basis.values())).get('balance')
            if stored is not None:
                self.session_options['balance'] = float(stored.flatten()[0])
        if self.basis is None:
            self.basis = next(iter(bases.values()), None)
        warm = states.get(self.bound_side)
        if self.basis is None and warm and any(
                state.eta is not None and state.eta.numel()
                for state in warm.values()):
            raise ValueError('A multi-ellipsoid warm start requires its matching basis.')
        return warm

    def initial_problem(self):
        """The problem of the final objective on the starting intervals: `(problem, coef)`.

        A cold start builds domain, constraints and theorem of every layer (extra lines in a fresh
        call only); a continuing call takes the stored constraints, which hold on the given
        intervals, with their intercepts tightened to them.
        """
        net = self.net
        if self.basis is None:
            self.assembler = LayerAssembler(net, segments(net), self.settings)
            self.generator = self.assembler.generator
            return start_problem(
                net, self.final_name, self.signed_C, self.assembler, self.intervals,
                plane_count=0 if self.continuing else self.extra_planes)
        problem, coefficient = continued_problem(
            net, self.final_name, self.signed_C, self.basis, self.intervals)
        # Then what else the activation changes on the given intervals (`sdp_refine`; ReLU:
        # the chords, so that a split neuron is exact).
        layers = []
        for layer in problem.layers:
            layer = self.tighten(layer)
            layers.append(layer.with_quadratic_bounds(net[layer.name].sdp_refine(
                *self.intervals[layer.name], layer.constraints.quadratic_bounds)))
        return replace(problem, layers=tuple(layers)), coefficient

    def starting_point(self):
        """The intervals the call starts from, as the nodes hold them; no pass of its own.

        `_get_optimized_bounds` has already run the CROWN pass (`init_alpha`) or the pass on
        the given intervals. Given intervals are taken as they are; reference intervals tighten the
        others.
        """
        given, reference = self.interm_bounds or {}, self.reference_bounds or {}
        self.stages = {n.name: n.opt_stage for n in self.activations}
        self.reuse_alpha = bool(self.activations) and all(
            self.final_name in n.alpha for n in self.activations)
        self.intervals, self.graph_layout = {}, {}
        for n in self.activations:
            name = n.inputs[0].name
            lower, upper = given.get(name, (n.inputs[0].lower, n.inputs[0].upper))
            if lower is None or upper is None:
                raise ValueError(
                    f'SDP-CROWN needs the interval of {name}: give it in interm_bounds, '
                    'or start with init_alpha.')
            if name not in given and name in reference:
                lower = torch.maximum(lower, reference[name][0])
                upper = torch.minimum(upper, reference[name][1])
            # Shape and dtype of the intervals as the graph stores them.
            self.graph_layout[n.name] = (lower.shape, lower.dtype)
            self.intervals[n.name] = tuple(
                v.detach().clone().flatten(1).to(self.dtype) for v in (lower, upper))

    def restore_stages(self):
        """Put back the `opt_stage` every activation had when the call started."""
        for n in self.activations:
            n.opt_stage = self.stages[n.name]

    def tighten(self, layer, keep_better=True):
        """A layer with its quadratic bound intercepts recomputed on its interval.

        Shapes stay; `keep_better=False` discards the old intercepts
        (`sdp_tighten` of the activation).
        """
        node = self.net[layer.name]
        lower, upper = self.intervals[layer.name]
        bounds = layer.constraints.quadratic_bounds
        # While PDHG alternates with alpha, pair 0 (the line from alpha) is
        # maintained by that loop and is left as it is here.
        keep_line = bool(self.alpha_rounds and self.basis is not None)
        if keep_line:
            bounds = bounds._replace(**{
                name: getattr(bounds, name)[..., 1:] for name in PAIR_FIELDS})
        bounds = node.sdp_tighten(lower, upper, bounds, keep_better=keep_better)
        if keep_line:
            bounds = bounds._replace(**{
                name: torch.cat((getattr(layer.constraints.quadratic_bounds, name)[..., :1],
                                 getattr(bounds, name)), -1)
                for name in PAIR_FIELDS})
        return layer.with_quadratic_bounds(bounds)

    def refresh(self, session):
        """Tighten the intercepts of a running session to the current intervals."""
        session.refresh_intercepts({
            layer.name: self.tighten(layer).constraints.quadratic_bounds
            for layer in session.split.problem.layers})

    def refill_slots(self, problem, coefficient, warm):
        """Bounds and sectors built on the intervals of this call, in the spare slots."""
        if self.basis is None or any(
                'spare_slots' not in self.basis[layer.name]
                for layer in problem.layers):
            raise ValueError('The stored state has no spare slots to refill.')
        if warm is None:
            # The earlier call solved the other bound side: its constraints
            # are here but no multipliers for this side yet.
            cold = SplitBoundProblem(problem, coefficient)
            warm = cold.decode(cold.initial)
        from .constraints.layer import refresh_slots
        problem, warm, self.slot_updates = refresh_slots(
            self.net, problem, warm, self.intervals)
        if self.slot_updates['layers']:
            # ReLU layers have no slots (constraints.layer.slot_counts).
            logger.debug('SDP spare slots: %s', self.slot_updates)
        return problem, warm

    # ------------------------------------------------------------------
    # Intermediate layers
    # ------------------------------------------------------------------
    def plan_jobs(self):
        """Split the neuron objectives of every intermediate layer into jobs.

        Layer `depth >= 1` has `2 n` objectives, `batch_size` per job (all in one job with
        Adam). In patches mode, where `problem.plan_patches` has patches for a layer, a job
        is a set of its pixels with all channels and both sides; a patch is smaller than a layer,
        so a job takes proportionally more objectives.
        """
        self.jobs, self.prepared, self.patch_plans = [], {}, {}
        # The layers in front of a layer on patches, on the current
        # intervals: (depth, layers), see patch_prefix.
        self.patch_layers = (None, ())
        if not self.recursive:
            return
        problem = self.problem
        common = ()
        if len(problem.layers) > 1:
            # The earlier layers for all neuron objectives, CROWN lines averaged over the final
            # ones; averaging rounds in float32, so the intercepts are computed afresh (once).
            template, _ = neuron_objectives(
                problem, self.coefficient, len(problem.layers) - 1, [0])
            common = tuple(self.tighten(layer, keep_better=False)
                           for layer in template.layers)
        links = [layer.link for layer in problem.layers]
        for depth, layer in enumerate(problem.layers[1:], 1):
            # A fresh call replaces what an earlier call left for this layer.
            clear_split_state(self.net, self.net[layer.name].inputs[0].name)
            self.prepared[depth] = common[:depth]
            width = layer.domain.zhat.shape[-1]
            size = self.batch_size or 2 * width     # None: the whole layer
            # Lines optimized for each objective (the alpha phases) differ
            # between the objectives of one pixel; they stay on full layers.
            plan = (plan_patches(links, depth)
                    if self.patches and not self.endpoint_alpha else None)
            options = dict(self.session_options)    # shared by the layer's jobs
            if plan is not None:
                self.patch_plans[depth] = plan
                # Pixels per job: every pixel has two objectives per channel.
                size = (plan.pixels if self.batch_size is None else
                        max(1, int(size * plan.saving) // (2 * plan.shape[0])))
                for begin in range(0, plan.pixels, size):
                    pixels = list(range(begin, min(begin + size, plan.pixels)))
                    self.jobs.append(dict(
                        name=layer.name, depth=depth, pixels=pixels,
                        ids=plan.objectives(pixels), steps=0, options=options,
                        last=begin + size >= plan.pixels))
                continue
            for begin in range(0, 2 * width, size):
                self.jobs.append(dict(
                    name=layer.name, depth=depth,
                    ids=list(range(begin, min(begin + size, 2 * width))),
                    steps=0, options=options,
                    last=begin + size >= 2 * width))

    def patch_prefix(self, depth):
        """The layers in front of `depth` on the current intervals, for a layer on patches.

        The earlier intervals do not change while the layer is bounded, so the intercepts are
        tightened once, on full layers, before they are cut to the patches of each job.
        """
        if self.patch_layers[0] != depth:
            self.patch_layers = (depth, self.prefix_layers(depth) if self.rebuild
                                  else tuple(self.tighten(layer)
                                             for layer in self.prepared[depth]))
        return self.patch_layers[1]

    def prefix_layers(self, depth):
        """The layers in front of `depth` rebuilt on the current intervals (`rebuild`).

        Done once per layer: the earlier intervals are final when its jobs run.
        """
        if self.rebuilt[0] != depth:
            self.rebuilt = (depth, tuple(
                self.assembler.layer(k, self.intervals, 1, plane_count=self.extra_planes)
                for k in range(depth)))
        return self.rebuilt[1]

    def patch_problem(self, depth, pixels):
        """The problem of the neurons of some pixels of layer `depth`, on patches.

        Returns `(problem, coefficient, job)` (problem.patch_objectives), on the current
        intervals.
        """
        problem, c, job = patch_objectives(
            self.net, self.problem, self.coefficient, depth, pixels,
            self.patch_prefix(depth), self.patch_plans[depth],
            self.assembler.generator)
        return self.intermediate_form(problem), c, job

    def job_problem(self, depth, ids):
        """The problem of some neuron objectives of layer `depth`, on full layers.

        Its intercepts are those of the intervals at the start of the call;
        the caller tightens them to the current ones.
        """
        prefix, c = neuron_objectives(
            self.problem, self.coefficient, depth, ids,
            self.prefix_layers(depth) if self.rebuild else self.prepared[depth])
        if self.endpoint_planes:
            # Lines from the alpha of these objectives, built on the
            # intervals the first job of the layer sees.
            if depth not in self.plane_intervals:
                self.plane_intervals[depth] = {
                    layer.name: tuple(v.clone() for v in self.intervals[layer.name])
                    for layer in prefix.layers}
            target = self.problem.layers[depth]
            prefix, record = endpoint_planes(
                self.net, prefix, c, self.net[target.name].inputs[0].name, ids,
                target.domain.zhat.shape[-1], self.plane_intervals[depth])
            self.plane_updates.append(record)
        return self.intermediate_form(prefix), c

    def intermediate_form(self, problem):
        """Put a problem of neuron objectives in the form of the intermediate bounds.

        That is the ellipsoid form everywhere, unless `affine_image_intermediate` is set.
        """
        if self.settings.form.intermediate:
            return problem
        return replace(problem, layers=tuple(replace(layer, form=EllipsoidForm())
                                             for layer in problem.layers))

    def bound_layer(self, depth):
        """Bounds `[batch, n]` of layer `depth` from the ordinary backward pass.

        The earlier activations compute `(g, h)` from the multipliers stored for this start node,
        as in the final pass. On patches the pass starts from the library's identity `Patches`
        (`BoundedModule.get_sparse_C`), so the activations receive patches as they will then.
        """
        net = self.net
        start = net[self.problem.layers[depth].name].inputs[0]
        fixed = {}
        for layer in self.problem.layers[:depth]:
            shape, dtype = self.graph_layout[layer.name]
            fixed[net[layer.name].inputs[0].name] = tuple(
                v.reshape(shape).to(dtype) for v in self.intervals[layer.name])
        C = None
        if depth in self.patch_plans:
            C, *_ = net.get_sparse_C(start, (False, None, None))
        try:
            bounds = net.compute_bounds(
                x=self.x, C=C, method='backward', reuse_alpha=True,
                final_node_name=start.name, interm_bounds=fixed)
        finally:
            self.restore_stages()
        return tuple(v.flatten(1).to(self.dtype) for v in bounds[:2])

    def run_job(self, job, steps, pending):
        """Advance one job, store its multipliers, and bound the layer if done."""
        name, ids, depth = job['name'], job['ids'], job['depth']
        plan = self.patch_plans.get(depth)
        if (self.intermediate_iterations > 0 and not self.adam and self.remaining() > 0
                and name not in self.balance_probes):
            self.probe_balance(job, plan)

        if plan is None:
            job_patches = None
            prefix, c = self.job_problem(depth, ids)
            session = self.Session(prefix, c, **job['options'], **self.warm(job))
            # Intervals of earlier layers have changed since the constraints
            # of this job were built.
            self.refresh(session)
        else:
            prefix, c, job_patches = self.patch_problem(depth, job['pixels'])
            session = self.Session(prefix, c, **job['options'], **self.warm(job))
        result = self.advance(
            session, steps,
            generator=None if job_patches is None else job_patches.generator)
        solved = session.split.problem
        if self.endpoint_alpha:
            result, solved, record = self.refine_endpoints(
                session, result, self.net[name].inputs[0].name, ids,
                self.problem.layers[depth].domain.zhat.shape[-1])
            if record is not None:
                self.endpoint_alpha_updates.append(record)
        self.store_job(job, result.states, solved, session.split.coefficient,
                       job_patches=job_patches, width=pending[name][0].shape[-1])
        job['steps'] = session.step
        # Free the job before the backward pass of bound_layer.
        del session, result, prefix, c, solved, job_patches
        if job['last']:
            self.finish_layer(job, pending)

    def probe_balance(self, job, plan):
        """Choose the step balance of the layer of `job` on a few of its objectives."""
        depth = job['depth']
        if plan is None:
            width = self.problem.layers[depth].domain.zhat.shape[-1]
            scout_ids = torch.linspace(
                0, 2 * width - 1, min(8, 2 * width)).round().long().tolist()
            scout, c = self.job_problem(depth, scout_ids)
            scout = replace(scout, layers=tuple(
                self.tighten(layer) for layer in scout.layers))
        else:
            # On patches, two pixels clear of the border: the centre of the layer
            # and the centre of its top-left quarter.
            _, height, width = plan.shape
            scout, c, _ = self.patch_problem(depth, sorted({
                (height // 2) * width + width // 2,
                (height // 4) * width + width // 4}))
        balance, record = choose_split_balance(
            scout, c, horizon=self.intermediate_iterations)
        job['options']['balance'] = balance
        self.balance_probes[job['name']] = record

    def store_job(self, job, states, solved, coefficient, *, job_patches, width):
        """Leave the multipliers and constraints of a job on the nodes.

        As alpha, they stay on the earlier activations with the job's layer as start node:
        `+z_i` is row `i` of the lower side, `-z_i` row `i` of the upper side. `width`
        is the number of neurons of the layer.
        """
        net, device = self.net, self.C.device
        start_name = net[job['name']].inputs[0].name
        # Only a call for the final node is continued later, so the dual
        # variables of the iterations are not kept for an intermediate one.
        states = {
            layer: replace(state, allocation_dual=None, geometry_dual=None,
                           split_root_dual=None, split_anchor_dual=None)
            for layer, state in states.items()}
        if job_patches is None:
            index = torch.as_tensor(job['ids'], device=device)
            basis = export_basis(solved, coefficient, self.intervals, self.root)
            for side, select in (('lower', index < width), ('upper', index >= width)):
                select = select.nonzero().flatten()
                if select.numel():
                    store_split_rows(net, start_name, side, index[select] % width,
                                     width, states, basis, select)
            return
        # The intervals and the patch geometry of each record, then from the job layout (a
        # batch element per pixel) to that of the nodes (a row per neuron).
        boxes = {
            layer.name: tuple(
                job_patches.cut(v[None], j)[0] for v in self.intervals[layer.name])
            for j, layer in enumerate(solved.layers)}
        basis = export_basis(solved, coefficient, boxes, None)
        for j, layer in enumerate(solved.layers):
            basis[layer.name]['patch'] = job_patches.geometry(j, coefficient)
        states, basis, neurons = job_patches.as_neurons(states, basis)
        rows = torch.arange(len(neurons), device=neurons.device)
        for side, select in (('lower', rows), ('upper', rows + len(neurons))):
            store_split_rows(net, start_name, side, neurons.to(device),
                             width, states, basis, select.to(device),
                             pixels=job_patches.pixels.to(device),
                             pixel_count=job_patches.plan.pixels)

    def finish_layer(self, job, pending):
        """Bound the layer of `job` once every row of it has multipliers.

        Its bounds are what the backward pass gives for them, intersected with `pending`; later
        layers build on them.
        """
        net, name = self.net, job['name']
        self.bounded_layers.add(name)
        lower, upper = self.bound_layer(job['depth'])
        lower = torch.maximum(pending[name][0], lower)
        upper = torch.minimum(pending[name][1], upper)
        # Later layers already use the new interval.
        dtype = net[name].inputs[0].lower.dtype
        pending[name] = [v.to(self.dtype) for v in
                         outward_box_cast(lower, upper, dtype=dtype)]
        self.intervals[name] = pending[name]
        if self.drop_states:
            # The interval is final; the multipliers it came from are not
            # needed again (publish passes the interval as fixed).
            clear_split_state(net, net[name].inputs[0].name)
            self.dropped_layers.add(name)

    def sweep(self):
        """One Gauss-Seidel sweep: the intermediate layers in order, then the final objective.

        Each layer uses the intervals the layers before it tightened. Returns the final session
        result.
        """
        pending = {name: [lower.clone(), upper.clone()]
                   for name, (lower, upper) in self.intervals.items()}
        if not self.recursive:
            self.calibrate_final()
            self.advance(self.final, self.iterations, need_result=False)
        for job in self.jobs:
            # Every job runs, with zero steps past the time limit or after the joint Adam loop: its
            # starting multipliers reproduce the CROWN bound, so every row gets multipliers.
            self.run_job(job, 0 if self.joint else self.intermediate_iterations, pending)
        # The constraints must hold on the intervals as the graph will store
        # them: round outwards to its dtype.
        for name, (lower, upper) in pending.items():
            dtype = self.net[name].inputs[0].lower.dtype
            lower, upper = (v.to(self.dtype) for v in
                            outward_box_cast(lower, upper, dtype=dtype))
            pending[name] = [lower, upper]
            if bool((lower > upper).any()):
                raise RuntimeError(f'Inconsistent recursive SDP intervals at {name}.')
        self.intervals = pending
        if self.recursive:
            if self.rebuild:
                self.rebuild_final()
            else:
                if self.joint:
                    self.final.load(self.joint.final_warm)
                self.refresh(self.final)
            self.calibrate_final()
            self.advance(self.final, 0 if self.joint else self.iterations, need_result=False)
        return self.final.result()

    def warm(self, job):
        """Extra arguments of the session of a job: the parameters the joint Adam loop left."""
        return {} if self.joint is None else dict(warm=job['warm'])

    def rebuild_final(self):
        """The final session on layers rebuilt on the current intervals (`rebuild`).

        It starts from the multipliers of the old session (the shapes are the same) or from the
        CROWN bound, whichever is better.
        """
        spec = self.coefficient.shape[0]
        layers = tuple(self.assembler.layer(k, self.intervals, spec, start=self.final_name,
                                            plane_count=self.extra_planes)
                       for k in range(len(self.problem.layers)))
        problem = replace(self.final.split.problem, layers=layers)
        problem, coefficient, _ = cast_problem(problem, self.final.split.coefficient, {}, DTYPE)
        states = self.final._states()
        step, started = self.final.step, self.final.started
        extra = {} if self.joint is None else dict(warm=self.joint.final_warm)
        self.final = self.Session(problem, coefficient, states, **self.session_options, **extra)
        self.final.step, self.final.started = step, started
        self.problem = problem

    # ------------------------------------------------------------------
    # PDHG steps with ellipsoid updates
    # ------------------------------------------------------------------
    def calibrate_final(self):
        """Choose the step balance of the final session once (fresh calls only)."""
        if (not self.continuing and self.iterations > 0 and not self.adam
                and self.remaining() > 0 and 'final' not in self.balance_probes):
            balance, record = choose_split_balance(
                self.final.split.problem, self.final.split.coefficient,
                horizon=self.iterations)
            self.final.set_balance(balance)
            self.balance_probes['final'] = record

    def proved(self, session):
        """Whether every row satisfies `stop_criterion_func`.

        As alpha/beta-CROWN stops a domain (and the root) early. The running
        objective screens; the evaluated bound decides.
        """
        stop = self.opts.get('stop_criterion_func')

        def all_stopped(lower):
            value = stop(lower.transpose(0, 1).to(self.C))
            return (isinstance(value, (bool, Tensor))
                    and bool(torch.as_tensor(value).all()))
        try:
            if not all_stopped(session.best.reshape(session.split.leading)):
                return False
            return all_stopped(session.result().lower.reshape(session.split.leading))
        except (TypeError, ValueError, RuntimeError):
            # A criterion made for other rows (a shape mismatch) cannot stop this run.
            return False

    def advance(self, session, steps, need_result=True, generator=None):
        """Make `steps` iterations on a session; a fresh call updates its ellipsoids on the way.

        With `count > 1` ellipsoids per layer those shaped by m are added after half the
        steps; then, `refresh_count` times evenly spaced, the ellipsoids are recomputed on the
        current intervals and/or reshaped by the dual variables. The budget is only divided, never
        extended. `generator` holds the sets the ellipsoids must contain (on patches a
        `problem.PatchGenerator`).
        """
        opts, net, ellipsoids = self.opts, self.net, self.ellipsoid_set
        if generator is None:
            generator = (self.assembler.generator if self.assembler is not None
                         else self.generator)
        if self.alpha_rounds and session is self.final:
            # The alternating loop of step 5 spends this budget.
            return None
        count = ellipsoids.count
        if self.continuing or count <= 1 or steps < 2:
            # No ellipsoids to add. The final objective stops once every row satisfies the stop
            # criterion of the verifier, as the Adam loop of alpha-CROWN does.
            early_stop = (self.bound_side == 'lower'
                          and callable(opts.get('stop_criterion_func'))
                          and session is self.final)
            return session.advance(
                steps, max_time=self.remaining(), return_result=need_result,
                stop_when=self.proved if early_stop else None)

        session.advance(steps // 2, max_time=self.remaining(), return_result=False)
        if self.remaining() > 0:
            from .domain.ellipsoids import ellipsoids_from_m
            before = time.monotonic()
            d, records = ellipsoids_from_m(net, generator, session, count)
            installed = session.refresh_geometry(d, require_improvement=False)
            self.geometry_updates.append(dict(
                layers=records, installed=installed,
                embedding_change=getattr(session, 'geometry_embedding_change', None),
                seconds=time.monotonic() - before,
                objectives=session.split.coefficient.shape[0]))
        rest = steps - steps // 2
        if (ellipsoids.refresh or ellipsoids.dual_axes) and self.remaining() > 0:
            from .domain.ellipsoids import update_ellipsoids
            events = min(ellipsoids.refresh_count, max(1, rest - 1))
            completed = 0
            for event in range(events):
                target = rest * (event + 1) // (events + 1)
                session.advance(target - completed, max_time=self.remaining(),
                                return_result=False)
                completed = target
                if self.remaining() <= 0:
                    break
                # Adam has no dual variables to shape ellipsoids with.
                d, record = update_ellipsoids(
                    net, generator, session, self.intervals, refresh=ellipsoids.refresh,
                    dual=ellipsoids.dual_axes and not self.adam,
                    contraction_steps=ellipsoids.contraction_steps)
                record.update(session_step=session.step, refresh_index=event)
                record['installed'] = session.refresh_geometry(
                    d, require_improvement=False,
                    rescale_eta=record.get('joint_contraction', False))
                record['embedding_change'] = getattr(
                    session, 'geometry_embedding_change', None)
                record['objectives'] = session.split.coefficient.shape[0]
                self.adaptive_updates.append(record)
            rest -= completed
        return session.advance(rest, max_time=self.remaining(),
                               return_result=need_result)

    # ------------------------------------------------------------------
    # Alpha phases (optional; see "Lines from alpha" at the end of the file)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def alternate_alpha(self, session, steps, *, rounds, alpha_steps, lr, start, C,
                        interm_bounds, neuron_objectives=False):
        """Alternate alpha-CROWN steps on alpha with PDHG runs; keep the best round of every row.

        Each of `rounds` rounds fixes the current multipliers on the nodes for `start`, takes
        `alpha_steps` alpha-CROWN steps (`native_alpha_steps`) and restarts PDHG from the
        same multipliers on the lines of the new alpha, with a share of `steps`. `C`
        `[batch, spec, *start shape]` is the objective of `session` on `start`. Returns
        `(problem, result, record)`: a matching problem and result, and timings.
        """
        net, before = self.net, time.monotonic()
        options = dict(
            balance=session.balance, history=session.history, block=session.block,
            acceleration_interval=session.acceleration_interval)
        coefficient = session.split.coefficient
        spec = coefficient.shape[0]
        nodes = [net[layer.name] for layer in session.split.problem.layers]
        if any(start not in node.alpha or node.alpha[start].shape[1] != spec
               for node in nodes):
            raise ValueError(
                'The alpha phases need dense alpha of the objectives on the nodes; '
                'they do not initialize alpha.')
        best = current = session.result()
        best_problem = session.split.problem
        best_alpha = {node.name: node.alpha[start].detach().clone() for node in nodes}
        records, total_steps = [], session.step
        for round_index in range(rounds):
            if self.remaining() <= 0:
                break
            warm = current.states
            t = time.monotonic()
            with kept_split_state(net, start):
                store_fixed_multipliers(net, start, session.split.problem, coefficient,
                                        warm, self.intervals, self.root)
                native_alpha_steps(net, self.x, C, start, interm_bounds, alpha_steps,
                                   lr, self.remaining, neuron_objectives)
            alpha_seconds = time.monotonic() - t
            t = time.monotonic()
            session = SplitBoundSession(
                alpha_pair_problem(net, session.split.problem, start, spec),
                coefficient, warm, **options)
            setup_seconds = time.monotonic() - t
            budget = steps // rounds + (round_index < steps % rounds)
            result = session.advance(budget, max_time=self.remaining())
            current = result
            total_steps += session.step
            improved = result.lower > best.lower
            best_problem = select_problem(improved, session.split.problem, best_problem)
            best_alpha = {node.name: _alpha_rows(improved, node.alpha[start],
                                                 best_alpha[node.name])
                          for node in nodes}
            best = select_result(improved, result, best)
            records.append(dict(
                alpha_steps=alpha_steps, pdhg_steps=session.step,
                improved_rows=int(improved.sum()), alpha_seconds=alpha_seconds,
                setup_seconds=setup_seconds, minimum=float(best.lower.min())))
        for node in nodes:
            node.alpha[start] = best_alpha[node.name].to(node.alpha[start])
        best = replace(best, iterations=total_steps)
        return best_problem, best, dict(
            rounds=records, alpha_steps=alpha_steps * len(records),
            seconds=time.monotonic() - before)

    def refine_endpoints(self, session, result, start, ids, width):
        """The alternating alpha/PDHG phase for one job bounding neurons `ids` of `start`.

        Objective `i < width` is the lower bound of neuron `i`, else the upper bound of neuron
        `i - width`. The alpha and the intervals of the job are installed for
        `alternate_alpha` and put back afterwards. Returns the improved result, its problem
        and a record.
        """
        if self.remaining() <= 0:
            return result, session.split.problem, None
        net, opts = self.net, self.opts
        start_node = net[start]
        # The alpha-CROWN call bounds the start node for `ids` only and
        # leaves that on the node; its own interval is put back afterwards.
        start_bounds = start_node.lower, start_node.upper
        saved = []
        try:
            for layer in session.split.problem.layers:
                node = net[layer.name]
                source = node.alpha.get(start)
                if source is None or source.shape[1] != width:
                    raise ValueError(
                        'The alpha phase of neuron objectives needs dense alpha of the start '
                        'node on every layer.')
                saved.append((node, source, node.inputs[0].lower, node.inputs[0].upper))
                node.alpha[start] = select_endpoint_alpha(source, ids, width)
                lower, upper = self.intervals[layer.name]
                node.inputs[0].lower = lower.reshape_as(
                    node.inputs[0].lower).to(node.inputs[0].lower)
                node.inputs[0].upper = upper.reshape_as(
                    node.inputs[0].upper).to(node.inputs[0].upper)
            # The objectives as a specification of the start node: +e_i for
            # the lower bound of neuron i, -e_i for its upper bound.
            index = torch.as_tensor(ids, device=self.C.device, dtype=torch.long)
            batch = self.root.value.shape[0]
            C = torch.zeros(batch, len(ids), width, device=self.C.device, dtype=self.C.dtype)
            C[:, torch.arange(len(ids), device=index.device), index % width] = torch.where(
                index < width, 1., -1.).to(C)
            C = C.reshape(batch, len(ids), *start_node.output_shape[1:])
            interm_bounds = {node.inputs[0].name: (node.inputs[0].lower, node.inputs[0].upper)
                             for node, *_ in saved}
            problem, improved, record = self.alternate_alpha(
                session, self.intermediate_iterations,
                rounds=int(opts.get('sdp_alpha_rounds', 0)),
                alpha_steps=self.settings.split_pdhg.endpoint_alpha_steps,
                lr=self.settings.split_pdhg.alpha_lr,
                start=start, C=C, interm_bounds=interm_bounds, neuron_objectives=True)
            record.update(
                start=start, objectives=len(ids),
                mean_gain=float((improved.lower - result.lower).mean()),
                maximum_gain=float((improved.lower - result.lower).max()),
                minimum_gain=float((improved.lower - result.lower).min()))
            logger.debug('SDP endpoint alpha refinement: %s', record)
            return improved, problem, record
        finally:
            start_node.lower, start_node.upper = start_bounds
            for node, alpha, lower, upper in saved:
                node.alpha[start] = alpha
                node.inputs[0].lower, node.inputs[0].upper = lower, upper

    # ------------------------------------------------------------------
    # The end of a call
    # ------------------------------------------------------------------
    def publish(self, result, warm, alpha_updates):
        """Leave intervals, multipliers and constraints on the nodes."""
        net, opts, final = self.net, self.opts, self.final
        if opts.get('enable_beta_crown'):
            from .constraints.layer import publish_beta
            publish_beta(net, final.split.problem, result.states)
        for name, (lower, upper) in self.intervals.items():
            node = net[name].inputs[0]
            node.lower = lower.reshape_as(node.lower).to(node.lower)
            node.upper = upper.reshape_as(node.upper).to(node.upper)

        problem, states = final.split.problem, result.states
        # Empty slots for later continuing calls to fill.
        if self.reserve_slots:
            from .constraints.layer import reserve_slots, slot_counts
            problem, states = reserve_slots(problem, states, slot_counts(net, problem))
        basis = export_basis(problem, final.split.coefficient, self.intervals, self.root)
        if self.reserve_slots or self.refresh_slots:
            # Marks a stored state that has spare slots.
            for record in basis.values():
                record['spare_slots'] = torch.ones_like(record['lower'][..., :1])
        # The step balance this call ended with, for a call that continues
        # from here (float64: the number is used as it is).
        for record in basis.values():
            record['balance'] = torch.full_like(
                record['lower'][..., :1], final.balance, dtype=torch.float64)
        # Like the best alpha, the multipliers stay on the activation nodes
        # for this start node, together with the constraints they refer to.
        store_split_state(net, self.final_name, self.bound_side, states, basis)

        jobs = self.jobs
        net.sdp_split_diagnostics = dict(
            recursive=self.recursive, continuing=self.continuing,
            endpoint_planes=self.endpoint_planes,
            endpoint_plane_updates=self.plane_updates,
            endpoint_alpha_updates=self.endpoint_alpha_updates,
            extra_affine_planes=self.extra_planes,
            quadratic_pair_counts={
                l.name: l.constraints.quadratic_bounds.C_lower.shape[-1]
                for l in final.split.problem.layers},
            spare_slots=self.slot_updates,
            patch_layers={
                self.problem.layers[depth].name: plan.saving
                for depth, plan in self.patch_plans.items()},
            generator_records=(None if self.generator is None
                               else self.generator.records),
            warm_basis_restored=self.basis is not None,
            geometry_counts={l.name: l.domain.d.shape[-2]
                             for l in final.split.problem.layers},
            generator_axis_updates=self.geometry_updates,
            generator_adaptive_updates=self.adaptive_updates,
            balance=final.balance,
            acceleration_interval=final.acceleration_interval,
            balance_probes=self.balance_probes,
            alpha_envelopes_reused=self.reuse_alpha,
            physical_warm_started=bool(warm),
            auxiliary_dual_warm_started=final.dual_warm_started,
            alpha_iterations=0 if alpha_updates is None else alpha_updates['alpha_steps'],
            alpha_updates=alpha_updates,
            endpoint_objectives=sum(len(job['ids']) for job in jobs),
            beta_enabled=bool(opts.get('enable_beta_crown')),
            beta_variables=sum(s.split_beta.numel() for s in result.states.values()
                               if s.split_beta is not None),
            completed_endpoint_objectives=sum(
                len(job['ids']) for job in jobs
                if job['steps'] >= self.intermediate_iterations),
            final_iterations=final.step, rounds=len(self.trace), trace=self.trace,
            setup_seconds=self.setup_seconds,
            seconds=time.monotonic() - self.started)
        # The final problem, its coefficient and multipliers, for inspection.
        net.sdp_split_problem = (problem, final.split.coefficient, states)

        # The caller computes the bound, lA and A by an ordinary backward pass: layers bounded in
        # this call are recomputed there (reference), all other intervals are taken as they are.
        def interval(name):
            node = net[name].inputs[0]
            return node.name, (node.lower, node.upper)
        reference = dict(interval(name) for name in self.bounded_layers - self.dropped_layers)
        fixed = dict(self.interm_bounds or {})
        fixed.update(interval(name) for name in self.intervals)
        for name in reference:
            del fixed[name]
        return SplitOptimization(
            result.lower.transpose(0, 1).to(self.C), fixed, reference)


# ----------------------------------------------------------------------
# Lines from alpha
# ----------------------------------------------------------------------
# Polynomial pair 0 of every layer is the pair of CROWN lines, with slopes from alpha; the alpha
# phases change it while PDHG runs. A line from any alpha is a valid bound (the operator's own
# relaxation), so this only chooses which valid lines are used, in the anchored float32 form.

def _rows(mask, new, old):
    """`new` where `mask` [spec, batch] is set, else `old`."""
    if new is None:
        return None
    return torch.where(
        mask.reshape(*mask.shape, *([1] * (new.ndim - mask.ndim))), new, old)


def _alpha_rows(mask, new, old):
    """As `_rows` for alpha, which has a leading side axis."""
    return torch.where(
        mask.reshape(1, *mask.shape, *([1] * (new.ndim - 3))), new, old)


def _pair_zero(old, value):
    """`old` [..., q] with pair 0 replaced by `value` [...]."""
    return torch.cat((value.unsqueeze(-1), old[..., 1:]), -1)


@contextmanager
def kept_split_state(net, start):
    """What the nodes hold for the start node `start` is put back when the block ends."""
    saved = [(node, name, group[start])
             for node in net.get_enabled_alpha_activations()
             for name, group in getattr(node, 'sdp_split', {}).items() if start in group]
    try:
        yield
    finally:
        clear_split_state(net, start)
        for node, name, value in saved:
            split_group(node, name)[start] = value


def store_fixed_multipliers(net, start, problem, coefficient, states, boxes, root):
    """Put the multipliers of `problem` on the nodes for an alpha phase.

    `states` and the constraints on `boxes` go to start node `start`, side `lower`. The
    range multipliers (last pair) are stored as zero: the backward pass completes them from the
    coefficient that arrives, which changes with alpha.
    """
    fixed = {}
    for name, state in states.items():
        fixed[name] = state.clone()
        fixed[name].Gamma_lower[..., -1] = 0
        fixed[name].Gamma_upper[..., -1] = 0
    store_split_state(net, start, 'lower', fixed,
                      export_basis(problem, coefficient, boxes, root))


def native_alpha_steps(net, x, C, start, interm_bounds, steps, lr, remaining,
                       neuron_objectives=False):
    """`steps` alpha-CROWN iterations on the alpha of `start`, with the multipliers fixed.

    `net.compute_bounds` (CROWN-Optimized) with `sdp_fixed_multipliers`: every activation
    builds pair 0 from the alpha being optimized and reads the multipliers stored by
    `store_fixed_multipliers`. `keep_best` is off: a step usually raises some objectives
    and lowers others, so the caller keeps the best alpha of every objective by the PDHG bound
    instead. With `neuron_objectives` the bounds are summed and the stop criterion is not
    applied.
    """
    opts = net.bound_opts['optimize_bound_args']
    saved = dict(opts)
    stages = {n.name: (n.opt_stage, getattr(n, '_start', None))
              for n in net.get_enabled_alpha_activations()}
    try:
        opts.update({FIXED_MULTIPLIERS: True})
        opts.update(
            enable_alpha_crown=True, enable_beta_crown=False, init_alpha=False,
            fix_interm_bounds=True, iteration=steps, lr_alpha=lr,
            # The last alpha, not the best: see the docstring.
            keep_best=False, pruning_in_iteration=False,
            max_time=max(0., remaining()))
        if neuron_objectives:
            opts.update(loss_reduction_func=reduction_sum,
                        stop_criterion_func=lambda bound: False)
        # The PDHG code around runs without gradients; alpha-CROWN needs them.
        with torch.enable_grad():
            net.compute_bounds(
                x=x, C=C, method='CROWN-Optimized', bound_lower=True, bound_upper=False,
                final_node_name=start, interm_bounds=interm_bounds)
    finally:
        opts.clear()
        opts.update(saved)
        for node in net.get_enabled_alpha_activations():
            node.opt_stage, node._start = stages[node.name]
            # alpha-CROWN made every alpha an Adam parameter (with keep_best
            # it would put detached copies back instead).
            for value in node.alpha.values():
                value.requires_grad_(False)


@torch.no_grad()
def alpha_pair_problem(net, problem, start, spec):
    """`problem` with pair 0 of every layer from `node.alpha[start]`, `spec` objectives.

    The lines are computed in float64 on the interval of the node and rounded outward to float32.
    """
    layers = []
    for layer in problem.layers:
        node = net[layer.name]
        alpha, stage, old_start = node.alpha[start], node.opt_stage, getattr(node, '_start', None)
        interval = SimpleNamespace(lower=node.inputs[0].lower.detach().double(),
                                   upper=node.inputs[0].upper.detach().double())
        node.alpha[start] = alpha.detach().double()
        try:
            quadratic_bounds = alpha_pair(
                node, start, spec, 0, interval, layer.constraints.quadratic_bounds)
        finally:
            node.alpha[start] = alpha
            node.opt_stage, node._start = stage, old_start
        layers.append(layer.with_quadratic_bounds(quadratic_bounds))
    return replace(problem, layers=tuple(layers))


def select_problem(mask, new, old):
    """Quadratic bounds of `new` in the rows of `mask`, else of `old`."""
    return replace(new, layers=tuple(
        n.with_quadratic_bounds(type(n.constraints.quadratic_bounds)(*(
            _rows(mask, a, b)
            for a, b in zip(n.constraints.quadratic_bounds, o.constraints.quadratic_bounds))))
        for n, o in zip(new.layers, old.layers)))


def select_result(mask, new, old):
    """A session result with the rows of `mask` from `new`, else `old`."""
    states = {
        name: replace(state, **{
            f.name: _rows(mask, getattr(state, f.name),
                          getattr(old.states[name], f.name))
            for f in fields(state)})
        for name, state in new.states.items()}
    return replace(new, states=states, lower=_rows(mask, new.lower, old.lower))


def refine_with_alpha(net, compute, *args, **kwargs):
    """A fresh call followed by an alternating alpha/PDHG phase; `compute` is `solve`.

    For a fresh call of a lower bound (`solve_with_refinement` checks). The second phase is
    a continuing call on the intervals the first left, with `sdp_alpha_rounds` rounds of
    `sdp_pdhg_alpha_steps` alpha steps within `sdp_iterations` PDHG steps. Both phases share
    `max_time`.
    """
    opts = net.bound_opts['optimize_bound_args']
    before = time.monotonic()
    cap = float(opts.get('max_time', float('inf')))
    first = compute(net, *args, **kwargs)
    stop = opts.get('stop_criterion_func')
    if callable(stop) and bool(torch.as_tensor(stop(first.lower)).all()):
        return first
    if time.monotonic() - before >= cap:
        return first
    saved = dict(opts)
    pdhg = SDPSettings.from_options(saved).split_pdhg
    first_diagnostics = net.sdp_split_diagnostics
    intervals = {
        n.inputs[0].name: (n.inputs[0].lower.clone(), n.inputs[0].upper.clone())
        for n in net.get_enabled_alpha_activations()}
    options = dict(kwargs, interm_bounds=intervals)
    try:
        opts.update(
            sdp_continue=True, fix_interm_bounds=True,
            # The first phase reserved the spare slots, if any are wanted;
            # this one fills them like any continuing call.
            sdp_reserve_slots=False,
            sdp_refresh_slots=bool(saved.get('sdp_reserve_slots', False)),
            sdp_alpha_phase=(int(saved.get('sdp_alpha_rounds', 0)), pdhg.alpha_steps,
                             pdhg.alpha_lr),
            max_time=max(0., cap - (time.monotonic() - before)))
        second = compute(net, *args, **options)
        # The second phase keeps every interval fixed; the layers the first phase bounded keep
        # their multipliers on the nodes and are recomputed as after the first phase alone.
        second = second._replace(fixed=first.fixed, reference=first.reference)
        record = dict(
            before=first.lower.detach().cpu().tolist(),
            after=second.lower.detach().cpu().tolist(),
            seconds=time.monotonic() - before, root=first_diagnostics,
            final_phase=net.sdp_split_diagnostics)
        logger.debug('SDP root alpha continuation: %s', record)
        net.sdp_root_alpha_record = record
        # The diagnostics stay those of the first phase, with both visible.
        final_diagnostics = net.sdp_split_diagnostics
        net.sdp_split_diagnostics = dict(
            first_diagnostics, root_alpha_refinement=final_diagnostics,
            alpha_iterations=final_diagnostics['alpha_iterations'],
            final_iterations=(first_diagnostics['final_iterations']
                              + final_diagnostics['final_iterations']),
            seconds=time.monotonic() - before)
        return second
    finally:
        opts.clear()
        opts.update(saved)


@torch.no_grad()
def endpoint_planes(net, problem, coefficient, start, ids, width, boxes):
    """Pair 0 of a job from the alpha of its own neuron objectives, built on `boxes`.

    Where the earlier activations hold alpha for `start`, their lines for the objectives `ids`
    replace the averaged lines of `neuron_objectives`; alpha is not optimized here. Returns
    the problem and a record of which layers had such alpha.
    """
    started = time.monotonic()
    layers, records = [], []
    index = torch.as_tensor(ids, device=coefficient.device, dtype=torch.long)
    # Objective i < width is the lower bound of neuron i, else the upper bound.
    side, coordinate = (index >= width).long(), index % width
    for layer in problem.layers:
        node = net[layer.name]
        alpha = node.alpha.get(start)
        if alpha is None or alpha.shape[1] != width:
            layers.append(layer)
            records.append(dict(
                layer=layer.name, installed=False,
                reason='missing_dense_endpoint_alpha',
                available_starts=list(node.alpha)))
            continue
        stage, old_start = node.opt_stage, getattr(node, '_start', None)
        node.alpha[start] = alpha.detach().double().clone()
        node.opt_stage, node._start = 'opt', start
        lower, upper = boxes[layer.name]
        x = SimpleNamespace(
            lower=lower.reshape_as(node.inputs[0].lower).double(),
            upper=upper.reshape_as(node.inputs[0].upper).double())
        try:
            node.bound_relax(x, init=True, dim_opt=width)
            quad_bounds = layer.constraints.quadratic_bounds
            anchor = quad_bounds.anchor[..., 0].double()
            anchor_value = node.act_func(anchor)
            radius = torch.maximum((lower.double() - anchor).abs(),
                                   (upper.double() - anchor).abs())
            updates = {}
            for direction, p, q in (('lower', node.lw, node.lb),
                                    ('upper', node.uw, node.ub)):
                slope, bias = anchored_line(
                    p[side, coordinate].flatten(2), q[side, coordinate].flatten(2),
                    anchor, anchor_value, radius, direction == 'lower')
                values = dict(C=torch.zeros_like(slope), P=slope, Q=bias)
                updates.update({
                    letter + '_' + direction: _pair_zero(
                        getattr(quad_bounds, letter + '_' + direction), value)
                    for letter, value in values.items()})
            layers.append(layer.with_quadratic_bounds(quad_bounds._replace(**updates)))
            records.append(dict(layer=layer.name, installed=True))
        finally:
            node.alpha[start] = alpha
            node.opt_stage, node._start = stage, old_start
    return replace(problem, layers=tuple(layers)), dict(
        start=start, objectives=len(ids), layers=records,
        seconds=time.monotonic() - started)


def select_endpoint_alpha(alpha, ids, width):
    """The alpha rows of some neuron objectives, as alpha of `len(ids)` specs.

    `alpha` is `[2 k, width, batch, ...]` with a lower and an upper slot per neuron; objective
    `ids[j]` is a lower-bound problem, so its row fills both slots of spec `j`.
    """
    if alpha.shape[0] % 2 or alpha.shape[1] != width:
        raise ValueError('Expected dense native endpoint tangent parameters.')
    index = torch.as_tensor(ids, device=alpha.device, dtype=torch.long)
    sides, coordinates = index // width, index % width
    pairs = alpha.reshape(alpha.shape[0] // 2, 2, *alpha.shape[1:])
    chosen = pairs[:, sides, coordinates]
    return chosen[:, None].expand(-1, 2, *chosen.shape[1:]).reshape(
        alpha.shape[0], len(ids), *alpha.shape[2:]).clone()
