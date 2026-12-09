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
"""SDP-CROWN in the backward pass of activation operators.

An operator mixes in `SDPActivation` and, at the start of its `bound_backward`, returns
`self.sdp_bound_backward(...)` unless that is None. The relaxation is set by the constraints and
multipliers the optimizer stored on the node (`node.sdp_split`), so nothing here depends on the
activation function.
"""

from collections import OrderedDict
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ..patches import Patches, create_valid_mask, unify_shape
from .constraints import layer as constraints
from .theorem import general as theorem
from .theorem.form import EllipsoidForm, restore_form


class SDPState(NamedTuple):
    """The state `select_sdp_state` returns, with `[spec, batch]` (or patches) leading.

    The fields are the arguments of theorem.general.relax after the coefficient.
    """

    zhat: Tensor  # centre of the layer [spec, batch, n]
    sectors: Optional[theorem.Sectors]
    quadratic_bounds: theorem.QuadraticBounds
    multipliers: theorem.Multipliers
    d: Tensor  # ellipsoid axes [spec, batch, K, n]
    # The form of the layer (theorem/form.py); None: the ellipsoid form.
    form: Optional[object] = None


class SDPActivation:
    """Mixin that lets an activation operator take part in SDP-CROWN.

    Used as `class BoundRelu(SDPActivation, BoundTwoPieceLinear)` and
    `class BoundSShaped(SDPActivation, BoundOptimizableActivation)`. Of the subclasses of
    BoundSShaped, BoundTanh, BoundSigmoid, BoundGelu and BoundSin declare their function; the
    others declare nothing and are not SDP activations. An operator class declares, next to its
    CROWN relaxation:

        sdp_activation_kind                       'relu', 'tanh', 'sigmoid', ...
        sdp_activation_sector_centers(l, u, s)    `s` sector anchors per neuron
        sdp_activation_sector_center_lookup(l, u, s)
                                                  the same from a table (optional)
        sdp_activation_sector_bounds(l, u, zt)    slope range of sigma seen from anchors `zt`
        sdp_activation_line_pairs(l, u)           lines it always has (optional; ReLU: triangle)
        sdp_activation_quadratic_bounds(l, u, k)  `k` quadratic lower and upper bounds
                                                  (optional)
        sdp_activation_lipschitz                  largest `|sigma'|`
        sdp_default_sector_count                  sectors per neuron by default (3)
        sdp_sector_slope_allowance                rounding allowance of the slopes, in eps (32)

    The function and its derivatives are the operator's `act_func`, `d_act_func` and
    `d2_act_func`; the kernels are in constraints/sectors.py and
    constraints/quadratic_bounds.py. The `sdp_*` methods give the optimizer the constraints of a
    layer (constraints/layer.py), and `sdp_bound_backward` is the step of
    `bound_backward`.
    """

    # ------------------------------------------------------------------
    # Declared by each operator class
    # ------------------------------------------------------------------
    sdp_activation_kind = None
    sdp_default_sector_count = 3
    sdp_sector_slope_allowance = 32

    def sdp_activation_func(self, z):
        """Return `sigma(z)`: the operator's own function (`act_func`; ReLU has none)."""
        return F.relu(z) if self.sdp_activation_kind == 'relu' else self.act_func(z)

    def sdp_activation_line_pairs(self, lower, upper):
        """Return the lines the activation always has besides the CROWN lines: none by default."""
        return None

    def sdp_supported(self):
        """Return whether this operator class itself declares its sectors (`sdp_activation_*`).

        A subclass for another function (BoundSigmoid under BoundTanh) must not inherit them.
        """
        declared = type(self).__dict__
        return all(
            declared.get(name) is not None
            for name in (
                'sdp_activation_kind',
                'sdp_activation_sector_centers',
                'sdp_activation_sector_bounds',
            )
        )

    # ------------------------------------------------------------------
    # The constraints of this layer, as the optimizer asks for them
    # ------------------------------------------------------------------
    # Pair 0 is the pair of CROWN lines and follows alpha in the alpha phases of split-PDHG.
    # ReLU sets False: its own lines contain every CROWN line, and alpha only weighs the start.
    sdp_crown_pair = True

    def sdp_split_supported(self):
        """Return whether it is declared and the intercept routines know the function."""
        return self.sdp_supported() and self.sdp_activation_kind in constraints.SUPPORTED_KINDS

    def sdp_lines(self, spec, lower, upper, start=None):
        """Return the CROWN lines, `[spec, batch, n]` each, float32 (constraints/layer.py)."""
        return tuple(value.to(torch.float32) for value in constraints.crown_line_slopes(
            self, spec, lower, upper, start))

    def sdp_constraints(self, lower, upper, anchor, lines, plane_count=0):
        """Return sectors and quadratic bounds on `[lower, upper]` (constraints/layer.py)."""
        return constraints.build_constraints(self, lower, upper, anchor, lines,
                                             plane_count=plane_count)

    def sdp_tighten(self, lower, upper, quadratic_bounds, keep_better=True):
        """Return the intercepts on a tighter interval (constraints.layer)."""
        return constraints.tighten_quadratic_bounds(self, lower, upper, quadratic_bounds,
                                                    keep_better=keep_better)

    def sdp_refine(self, lower, upper, quadratic_bounds):
        """Return what else a tighter interval changes (constraints.layer)."""
        return constraints.refine_quadratic_bounds(self, lower, upper, quadratic_bounds)

    # Spare slots of a branch-and-bound child: three new pairs (tangent,
    # chord, quadratic) and one new sector.
    sdp_slot_pairs = 3
    sdp_slot_sectors = 1

    def sdp_interval_pairs(self, lower, upper, middle, center, quadratic_bounds):
        """Return new pairs on a narrower interval (constraints.layer.interval_pairs)."""
        return constraints.interval_pairs(self, lower, upper, middle, center, quadratic_bounds)

    def sdp_sector_slopes(self, lower, upper, anchors):
        """Return the slope ranges of the existing sectors on a narrower interval."""
        return constraints.sector_slopes(self, lower, upper, anchors)

    def sdp_interval_sector(self, lower, upper, middle, anchor):
        """Return a new sector at the midpoint of a narrower interval (constraints/layer.py)."""
        return constraints.interval_sector(self, lower, upper, middle, anchor)

    # Sectors and quadratic bounds of this layer on an interval.
    def _sdp_option(self, name, default):
        """Return option `sdp_<name>`; `default` if it is not set."""
        value = self.options.get('optimize_bound_args', {}).get('sdp_' + name)
        return default if value is None else value

    def sdp_sector_count(self):
        """Return the sectors per neuron: config `constraints.sectors`, else the class default."""
        value = self._sdp_option('sectors', self.sdp_default_sector_count)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError('SDP sector count must be an integer')
        if value < 0:
            raise ValueError('SDP sector count must be nonnegative')
        return value

    def sdp_quadratic_count(self):
        """Return the quadratic bounds per neuron: config `constraints.quadratic_bounds`."""
        value = self._sdp_option('quadratic_bounds', 0)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError('sdp_quadratic_bounds must be an integer.')
        if value < 0:
            raise ValueError('sdp_quadratic_bounds must be nonnegative.')
        if value and not callable(type(self).__dict__.get('sdp_activation_quadratic_bounds')):
            raise ValueError(
                'Quadratic SDP bounds are not implemented for '
                f'{self.sdp_activation_kind or type(self).__name__!r}.'
            )
        return value

    @staticmethod
    def _sdp_interval(lower, upper):
        """Return the interval, with an empty width widened to `8 eps (1 + |lower|)`.

        The kernels divide by the width; their results stay valid on the wider interval.
        """
        lower, upper = lower.detach(), upper.detach()
        width = 8 * torch.finfo(lower.dtype).eps * (1 + lower.abs())
        return lower, torch.where(upper > lower, upper, lower + width)

    def sdp_sector_anchors(self, lower, upper, count):
        """Return the sector anchors `[..., n, count]` on `[lower, upper]`.

        From `sdp_activation_sector_center_lookup` if the class that declares
        `sdp_activation_kind` has one (a subclass for another function, such as GELU under
        tanh, does not inherit it), else from `sdp_activation_sector_centers`.
        """
        owner = next(cls for cls in type(self).__mro__ if 'sdp_activation_kind' in vars(cls))
        lookup = vars(owner).get('sdp_activation_sector_center_lookup')
        if lookup is None:
            return self.sdp_activation_sector_centers(lower, upper, count)
        return lookup.__get__(self, type(self))(lower, upper, count)

    def sdp_sectors(self, lower, upper):
        """Return sector anchors and slope ranges on `[lower, upper]`, `[batch, *neuron shape]`.

        Returns `(Z_tilde, A_lower, A_upper)`, each `[batch, *neuron shape, s]`: the slope
        of sigma seen from each anchor `Z_tilde` lies in `[A_lower, A_upper]` on the interval.
        """
        lower, upper = self._sdp_interval(lower, upper)
        Z_tilde = self.sdp_sector_anchors(lower, upper, self.sdp_sector_count())
        A_lower, A_upper = self.sdp_activation_sector_bounds(
            lower.unsqueeze(-1), upper.unsqueeze(-1), Z_tilde
        )
        return Z_tilde.detach(), A_lower.detach(), A_upper.detach()

    def sdp_quadratic_bounds(self, lower, upper):
        """Return quadratic bounds `(C_l, P_l, Q_l, C_u, P_u, Q_u)` on `[lower, upper]`.

            .5 C_l z^2 + P_l z + Q_l  <=  sigma(z)  <=  .5 C_u z^2 + P_u z + Q_u

        Each is `[batch, *neuron shape, k]`; six empty tensors if `k = 0`.
        """
        count = self.sdp_quadratic_count()
        if count == 0:
            empty = lower.unsqueeze(-1)[..., :0]
            return (empty,) * 6
        lower, upper = self._sdp_interval(lower, upper)
        values = tuple(self.sdp_activation_quadratic_bounds(lower, upper, count))
        shape = (*lower.shape, count)
        if len(values) != 6 or any(
            not torch.is_tensor(value)
            or tuple(value.shape) != shape
            or value.dtype != lower.dtype
            or value.device != lower.device
            or not bool(torch.isfinite(value).all().item())
            for value in values
        ):
            raise ValueError(
                'Quadratic-bound provider returned invalid D/P/Q tensors; '
                f'expected six finite tensors of shape {shape}.'
            )
        return tuple(value.detach() for value in values)

    # ------------------------------------------------------------------
    # The node state and the step of bound_backward (the functions below, on the node)
    # ------------------------------------------------------------------
    def init_sdp_state(self):
        """Create the node state; called from the operator's constructor."""
        init_sdp_state(self)

    def drop_unused_sdp_parameters(self, keep_nodes):
        """Drop the state of start nodes that are no longer needed (see the function)."""
        drop_unused_sdp_state(self, keep_nodes)

    def sdp_bound_backward(self, last_lA, last_uA, start_node, unstable_idx=None, reduce_bias=True):
        """Run the SDP-CROWN step of `bound_backward` (see `sdp_bound_backward`)."""
        return sdp_bound_backward(self, last_lA, last_uA, start_node, unstable_idx, reduce_bias)


# ----------------------------------------------------------------------
# The node state and the step of bound_backward, for any activation node
# ----------------------------------------------------------------------
def init_sdp_state(node):
    """Create the node state `node.sdp_split`; called from the constructor.

    `node.sdp_split[group][start node name]` is a tensor `[1, spec, batch, ...]` (the layout
    of alpha), `group` being `split_<side>_<field>` for a multiplier or
    `basis_<side>_<field>` for constraint data, `<side>` `lower` or `upper`. A
    constraint field shared by all objectives may have a spec axis of length one. On patches it
    is `[1, neurons, batch, patch, ...]` (constraints once per pixel), with the basis field
    `patch`: size, stride and padding.
    """
    node.sdp_split = OrderedDict()


def drop_unused_sdp_state(node, keep_nodes):
    """Drop the state of start nodes not in `keep_nodes`; called from `drop_unused_alpha`."""
    for group in node.sdp_split.values():
        for start_name in list(group):
            if start_name not in keep_nodes:
                del group[start_name]


def stored_state(node, start_node, side):
    """Return the tensors stored on `node` for one start node and side.

    `{(kind, field): tensor [spec, batch, ...]}` with `kind` 'split' (a multiplier) or
    'basis' (constraint data); placeholders left by the BaB domain queue (as for alpha) are
    skipped.
    """
    wanted = ('lower', 'upper')[side]
    stored = {}
    for group, per_start_node in node.sdp_split.items():
        kind, group_side, field = group.split('_', 2)
        value = per_start_node.get(start_node.name)
        if group_side == wanted and isinstance(value, Tensor):
            stored[kind, field] = value[0]
    return stored


def sdp_crown_ready(node, last_lA, last_uA, start_node, reduce_bias):
    """Return whether `bound_backward` of `node` can use SDP-CROWN for this call.

    SDP-CROWN is on, the node is in an 'opt' or 'reuse' stage and holds multipliers for this
    start node on every requested side, and each coefficient is a dense tensor or `Patches`
    with a nonempty batch (pruning can remove every domain).
    """
    options = node.options.get('optimize_bound_args', {})
    if not (
        options.get('enable_SDP_GH_crown', False)
        and node.opt_stage in ('opt', 'reuse')
        and start_node is not None
        and reduce_bias
    ):
        return False
    requested = [
        (side, value) for side, value in enumerate((last_lA, last_uA)) if value is not None
    ]
    if not requested:
        return False
    for side, value in requested:
        if isinstance(value, Patches):
            value = value.patches
        if not (isinstance(value, Tensor) and value.ndim >= 2 and value.size(1) > 0):
            return False
        stored = stored_state(node, start_node, side)
        if ('split', 'Gamma_lower') not in stored or ('basis', 'd') not in stored:
            return False
    return True


def select_sdp_state(node, start_node, side, c, unstable_idx=None, grid=None):
    """Return the `SDPState` stored on `node` for `start_node` and `side`.

    Every tensor gets the leading shape of the coefficient `c`: `[spec, batch]`; for patches
    `[channels, batch, height, width]`, or `[neurons, batch]` with `unstable_idx`.

    Args:
        node: The activation node.
        start_node: The start node of the backward pass.
        side: 0 for the lower bound, 1 for the upper bound.
        c: The coefficient; only its shape, dtype and device are used.
        unstable_idx: Neurons of the start node: a 1-D tensor, or (channel, row, column).
        grid: For patches, the `(channels, height, width)` of the start node.
    """
    stored = stored_state(node, start_node, side)
    if grid is not None and isinstance(unstable_idx, tuple):
        # The neuron (channel, row, column) in the order of storage.
        channel, row, column = unstable_idx
        unstable_idx = (channel * grid[1] + row) * grid[2] + column
    spec, batch = c.shape[:2]

    def rows(kind, field):
        # A stored tensor [spec, batch, ...] for the rows of `c`, in its dtype; a stored
        # spec or batch axis of length one is shared by all rows.
        value = stored.get((kind, field))
        if value is None:
            return None
        value = value.to(c)
        if (grid is not None and kind == 'basis' and grid[0] > 1
                and value.size(0) == grid[1] * grid[2]):
            # Constraints on patches are stored once per pixel (solve.store_split_rows);
            # neuron (channel, pixel) uses those of its pixel.
            pixels = grid[1] * grid[2]
            if unstable_idx is not None:
                value = value.index_select(0, (unstable_idx % pixels).to(value.device))
                return value.expand(spec, batch, *value.shape[2:])
            value = value.reshape(1, grid[1], grid[2], *value.shape[1:]).movedim(3, 1)
            return value.expand(grid[0], batch, *value.shape[2:])
        if unstable_idx is not None and value.size(0) != 1:
            if not isinstance(unstable_idx, Tensor) or unstable_idx.ndim != 1:
                raise NotImplementedError(
                    'SDP-CROWN multipliers support only 1-D indices of '
                    'the neurons of the start node.'
                )
            value = value.index_select(0, unstable_idx.to(value.device))
        if grid is not None and unstable_idx is None:
            # [channels * height * width, batch, ...] -> [channels, batch, height, width, ...],
            # the leading shape of dense patches.
            value = value.reshape(*grid, *value.shape[1:]).movedim(3, 1)
            return value.expand(grid[0], batch, *value.shape[2:])
        return value.expand(spec, batch, *value.shape[2:])

    # Quadratic bounds, stored under the field names of theorem.general.QuadraticBounds.
    quadratic_bounds = theorem.QuadraticBounds(
        *(rows('basis', 'bounds_' + name) for name in theorem.QuadraticBounds._fields)
    )
    anchored = quadratic_bounds.anchor is not None
    if any(value is None for value in quadratic_bounds[:6]) or (
        anchored
        and (quadratic_bounds.anchor_value is None or quadratic_bounds.anchor_value_error is None)
    ):
        raise ValueError(
            f'{node.name}: incomplete quadratic bounds stored for {start_node.name}.'
        )

    # Sectors exist exactly when the optimizer stored their multipliers.
    sectors = None
    if ('split', 'Lambda') in stored:
        sectors = theorem.Sectors(
            Z_tilde=rows('basis', 'sector_Z_tilde'),
            sigma_Z=rows('basis', 'sector_values'),
            A_lower=rows('basis', 'sector_A_lower'),
            A_upper=rows('basis', 'sector_A_upper'),
            sigma_error=rows('basis', 'sector_value_error'),
        )
        if any(value is None for value in sectors[:4]):
            raise ValueError(
                f'{node.name}: incomplete sectors stored for {start_node.name}.'
            )

    multipliers = theorem.Multipliers(
        Gamma_lower=rows('split', 'Gamma_lower'),
        Gamma_upper=rows('split', 'Gamma_upper'),
        Lambda=rows('split', 'Lambda'),
        e=rows('split', 'e'),
        Omega=rows('split', 'Omega'),
        eta=rows('split', 'eta'),
        log_l=rows('split', 'log_l'),
    )
    # The affine-image form if an affine image is stored. W or the kernel is the same for
    # every row and is read from its broadcast view.
    def image_field(field):
        if ('basis', field) not in stored:
            return None
        if field in ('image_W', 'image_K', 'image_geometry', 'image_settings'):
            return stored['basis', field].to(c)
        return rows('basis', field)

    form = restore_form(image_field)
    return SDPState(
        zhat=rows('basis', 'zhat'),
        sectors=sectors,
        quadratic_bounds=quadratic_bounds,
        multipliers=multipliers,
        d=rows('basis', 'd'),
        form=form,
    )


def sdp_bound_backward(node, last_lA, last_uA, start_node, unstable_idx=None, reduce_bias=True):
    """Run the SDP-CROWN step of `bound_backward`; None if it does not apply.

    The upper side is the lower side of `-last_uA`, negated. A `Patches` coefficient goes to
    `relax_patches` if the state is stored on patches, and is written out as a matrix
    otherwise (as `BoundConv` does when it leaves patches mode).

    Returns:
        `[(lA, uA)], lbias, ubias` as `bound_backward` does, or None.
    """
    if not sdp_crown_ready(node, last_lA, last_uA, start_node, reduce_bias):
        return None

    def one_side(side, last_A, sign):
        on_patches = ('basis', 'patch') in stored_state(node, start_node, side)
        if follows_alpha(node) and (on_patches or unstable_idx is not None):
            raise NotImplementedError(
                f'{node.name}: pair 0 follows alpha only for a dense coefficient '
                'on all neurons of the start node.')
        if isinstance(last_A, Patches):
            if on_patches:
                return relax_patches(node, last_A, sign, start_node, side, unstable_idx)
            # [batch, spec, *neuron shape] -> [spec, batch, *neuron shape]
            last_A = last_A.to_matrix(node.output_shape).transpose(0, 1)
        elif on_patches:
            raise NotImplementedError(
                f'{node.name}: the multipliers of {start_node.name} are stored on '
                'patches, but the backward pass arrived with a dense coefficient.')
        index = unstable_idx
        if isinstance(index, tuple):
            # A convolutional start node: (channel, row, column) to the
            # index of the neuron in the flattened node.
            _, height, width = start_node.output_shape[1:]
            index = (index[0] * height + index[1]) * width + index[2]
        state = select_sdp_state(node, start_node, side, last_A, index)
        if follows_alpha(node):
            # An alpha phase of split-PDHG: alpha-CROWN optimizes alpha with the stored
            # multipliers fixed, so pair 0 is built from the current alpha.
            state = state._replace(quadratic_bounds=alpha_pair(
                node, start_node.name, last_A.shape[0], side, node.inputs[0],
                state.quadratic_bounds))
        g, h = relax_dense(sign * last_A, state)
        return sign * g, sign * h

    lA, lbias, uA, ubias = None, 0, None, 0
    if last_lA is not None:
        lA, lbias = one_side(0, last_lA, 1)
    if last_uA is not None:
        uA, ubias = one_side(1, last_uA, -1)
    return [(lA, uA)], lbias, ubias


def relax_patches(node, last_A, sign, start_node, side, unstable_idx=None):
    """Return the SDP-CROWN relaxation of `node` for a coefficient in patches.

    `last_A.patches` holds each start-node neuron's coefficient on one patch of this layer,
    `[channels, batch, height, width, c, k_h, k_w]` (all neurons) or
    `[neurons, batch, c, k_h, k_w]` (`unstable_idx`). The state is stored on the same
    patches, so each patch is relaxed as a layer of `c k_h k_w` neurons, with the entries in
    the padding zeroed as `BoundConv` does. Relaxes `sign * patches` and returns
    `sign * g` as `Patches` and `sign * h`.
    """
    stored = stored_state(node, start_node, side)
    patches = last_A.patches
    # 1. The patches must be the ones the multipliers were found for.
    stride = last_A.stride
    stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
    geometry = [*patches.shape[-2:], *stride, *unify_shape(last_A.padding)]
    expected = stored['basis', 'patch'].flatten(0, -2)[0].tolist()
    if (geometry != expected or last_A.inserted_zeros
            or any(unify_shape(last_A.output_padding))):
        raise NotImplementedError(
            f'{node.name}: the patches of {start_node.name} (size, stride, padding '
            f'{geometry}) are not the patches its multipliers are stored on '
            f'({expected}).')
    # 2. Entries in the padding are not coefficients.
    if not last_A.padding_pos_masked:
        patches = patches * create_valid_mask(
            node.output_shape, patches.device, patches.dtype, patches.shape[-2:],
            last_A.stride, last_A.inserted_zeros, last_A.padding,
            last_A.output_padding, last_A.unstable_idx)
    # 3. The relaxation of every patch.
    c = (sign * patches).flatten(-3)
    state = select_sdp_state(
        node, start_node, side, c, unstable_idx, grid=tuple(start_node.output_shape[1:]))
    g, h = relax(c, state)
    return last_A.create_similar(
        sign * g.reshape(patches.shape), padding_pos_masked=True), sign * h


def relax(c, state):
    """Return `(g, h)` with `c^T sigma(z) >= g^T z + h` for `c` `[..., n]`.

    `state` is an `SDPState` with the leading shape of `c`; see
    theorem.general.relax.
    """
    form = EllipsoidForm() if state.form is None else state.form
    return theorem.relax(
        c, state.zhat, state.sectors, state.quadratic_bounds, state.multipliers, state.d,
        form)


def relax_dense(c, state):
    """Return the SDP-CROWN relaxation for a dense coefficient `c` `[spec, batch, ...]`.

    Returns `g` shaped like `c` (the new `lA`) and `h` `[spec, batch]` (added to the
    bias) with `c^T sigma(z) >= g^T z + h` (`relax`). For an upper bound pass
    `-last_uA` and negate both.
    """
    spec, batch = c.shape[:2]
    g, h = relax(c.reshape(spec, batch, -1), state)
    return g.reshape_as(c), h


# ----------------------------------------------------------------------
# Pair 0 from alpha
# ----------------------------------------------------------------------
# Option of optimize_bound_args set for the alpha phases of split-PDHG
# (solve.native_alpha_steps): the alpha-CROWN loop runs with the stored multipliers fixed while
# pair 0 follows alpha.
FIXED_MULTIPLIERS = 'sdp_fixed_multipliers'


def follows_alpha(node):
    """Return whether pair 0 of `node` is built from its alpha in this backward pass."""
    return bool(node.options.get('optimize_bound_args', {}).get(FIXED_MULTIPLIERS)
                and node.sdp_crown_pair)


def _outward(value, lower):
    """Cast `value` to float32 and move it one step down (`lower`) or up.

    The step is added as a constant, so the gradient is that of the cast.
    """
    rounded = value.float()
    direction = torch.full_like(rounded, -torch.inf if lower else torch.inf)
    with torch.no_grad():
        correction = torch.nextafter(rounded, direction) - rounded
    return rounded + correction


def anchored_line(slope, intercept, anchor, anchor_value, radius, lower):
    """Return a line `p z + q` as an anchored float32 bound `p (z - a) + (q + p a - sigma(a))`.

    The slope is rounded to float32 and the intercept moved outwards by what that can cost on
    the interval (`radius` = largest `|z - a|`) plus a float64 allowance, then rounded
    outwards. `slope` and `intercept` are float64; returns float32 `(slope, bias)`.
    """
    rounded = slope.float()
    relative = intercept + slope * anchor - anchor_value
    allowance = (rounded.double() - slope).abs() * radius
    allowance = allowance + 64 * torch.finfo(torch.float64).eps * (
        1 + intercept.abs() + (slope * anchor).abs() + anchor_value.abs())
    bias = _outward(relative - allowance if lower else relative + allowance, lower)
    return rounded, bias


def alpha_pair(node, start, spec, side, interval, quadratic_bounds):
    """Return `quadratic_bounds` with pair 0 replaced by the CROWN lines of the current alpha.

    The operator's `bound_relax` computes them from `node.alpha[start]` for `spec`
    objectives; index `side` of `node.lw, node.lb` is the lower line and of
    `node.uw, node.ub` the upper one, both written in anchored float32 form
    (`anchored_line`). Differentiable in alpha; used by the alpha phases
    (`sdp_bound_backward`) and solve.alpha_pair_problem, which restore `node.opt_stage`
    and `node._start`.

    Args:
        node: The activation node.
        start: Name of the start node whose alpha is used.
        spec: Number of objectives.
        side: Index of the line in `node.lw` and `node.uw`.
        interval: The input interval, with `lower` and `upper` `[batch, *neuron shape]`.
        quadratic_bounds: theorem.general.QuadraticBounds with an anchor.
    """
    if quadratic_bounds.anchor is None:
        raise NotImplementedError(f'{node.name}: pair 0 from alpha needs anchored bounds.')
    node.opt_stage, node._start = 'opt', start
    node.bound_relax(interval, init=True, dim_opt=spec)
    anchor = quadratic_bounds.anchor[..., 0].double()
    anchor_value = node.act_func(anchor)
    radius = torch.maximum((interval.lower.flatten(1).double() - anchor).abs(),
                           (interval.upper.flatten(1).double() - anchor).abs())
    updates = {}
    for direction, slope, intercept in (('lower', node.lw[side], node.lb[side]),
                                        ('upper', node.uw[side], node.ub[side])):
        slope, bias = anchored_line(
            slope.flatten(2).double(), intercept.flatten(2).double(),
            anchor, anchor_value, radius, direction == 'lower')
        for letter, value in (('C', torch.zeros_like(slope)), ('P', slope), ('Q', bias)):
            old = getattr(quadratic_bounds, f'{letter}_{direction}')
            updates[f'{letter}_{direction}'] = torch.cat(
                (value.to(old).unsqueeze(-1), old[..., 1:]), -1)
    return quadratic_bounds._replace(**updates)


# ----------------------------------------------------------------------
# The groups stored on the nodes
# ----------------------------------------------------------------------
SIDES = ('lower', 'upper')
# Multipliers an optimizer may store: those of theorem.general.Multipliers, then auxiliary
# duals with which split-PDHG continues a run. Beta and the split history go through
# SparseBeta.
STATE_FIELDS = (
    'Gamma_lower',
    'Gamma_upper',
    'Lambda',
    'e',
    'Omega',
    'eta',
    'allocation_dual',
    'geometry_dual',
    'split_root_dual',
    'split_anchor_dual',
    'relu_offset',
    'log_l',
)


def split_group(node, name):
    """Return one group of an activation, `{start node: tensor}`, for writing.

    `name` is `split_<side>_<field>` or `basis_<side>_<field>`.
    """
    kind, _, rest = name.partition('_')
    side, _, field = rest.partition('_')
    if (
        kind not in ('split', 'basis')
        or side not in SIDES
        or not field
        or (kind == 'split' and field not in STATE_FIELDS)
    ):
        raise ValueError(f'Invalid split-PDHG state group: {name}.')
    return node.sdp_split.setdefault(name, OrderedDict())


def clear_split_state(net, start=None, sides=SIDES, kinds=('split', 'basis')):
    """Drop what is stored on the nodes: for every start node, or for `start`.

    `sides` and `kinds` restrict it, e.g. `kinds=('split',)` drops the
    multipliers and keeps the constraints.
    """
    prefixes = tuple(f'{kind}_{side}_' for kind in kinds for side in sides)
    for node in net.get_enabled_alpha_activations():
        groups = getattr(node, 'sdp_split', {})
        for name in [name for name in groups if name.startswith(prefixes)]:
            if start is not None:
                groups[name].pop(start, None)
            if start is None or not groups[name]:
                del groups[name]


def has_split_basis(net, start):
    """Return whether constraints for the start node `start` are on the nodes.

    Placeholders left by the BaB domain queue (as for alpha) do not count.
    """
    return any(
        name.startswith('basis_') and isinstance(group.get(start), Tensor)
        for node in net.get_enabled_alpha_activations()
        for name, group in getattr(node, 'sdp_split', {}).items()
    )
