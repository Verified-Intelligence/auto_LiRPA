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
"""Constraints of one activation layer in SDP-CROWN: sectors and quadratic bounds.

Polynomial pairs, [spec, batch, n, q], are ordered as follows: the CROWN lines (not for ReLU), the
lines of the activation, extra lines, the quadratic bounds, and last the range pair (C = P = 0).
Branch-and-bound calls also add split constraints and refill the spare slots.
"""

from dataclasses import replace
import math
import time

import torch

from ..theorem import general as theorem
from ..theorem.general import Sectors
from .quadratic_bounds import (
    activation_anchor, centered_activation_difference, centered_pair_intercepts, relu_chord_slope,
    relu_intercepts, relu_line_slopes, repair_centered_intercepts)
from .sectors import float32_interval, harden_sector_numbers, library_range

# Activations for which the intercept routines are implemented.
SUPPORTED_KINDS = ('tanh', 'sigmoid', 'sin', 'gelu', 'relu')


def activation_derivative(node, x, order):
    """First or second derivative (`order` 1 or 2) of the activation of `node` at `x`."""
    if order == 1:
        return node.d_act_func(x)
    second = getattr(node, 'd2_act_func', None)
    if second is None:
        from ...operators.s_shaped import d2sigmoid, d2tanh
        second = {'tanh': d2tanh, 'sigmoid': d2sigmoid}[node.sdp_activation_kind]
    return second(x)


@torch.no_grad()
def derivative_range(node, lower, upper, order=1):
    """Range of the first or second derivative of an activation on `[lower, upper]`, float64.

    The derivative is evaluated at the ends and at its known stationary points inside (sine
    through the library's BoundCos and BoundSin), then moved outward by
    `128 eps (1 + |low| + |high|)` and one unit in the last place.

    Args:
        node: The activation node; `node.sdp_activation_kind` selects the function.
        lower, upper: Interval ends, broadcast against each other.
        order: 1 or 2. ReLU has only order 1: its one-sided derivatives, exact.

    Returns:
        `(low, high)`, float64 tensors of the broadcast shape.
    """
    if order not in (1, 2):
        raise ValueError('Derivative order must be one or two.')
    kind = node.sdp_activation_kind
    lo, hi = torch.broadcast_tensors(lower.double(), upper.double())
    if (not bool(torch.isfinite(lo).all() and torch.isfinite(hi).all())
            or bool((lo > hi).any())):
        raise ValueError('Finite ordered scalar intervals are required.')
    if kind == 'relu':
        if order != 1:
            raise ValueError('ReLU has no second derivative.')
        return (lo >= 0).double(), (hi > 0).double()
    if kind == 'sin':
        from ...operators.trigonometric import BoundCos, BoundSin
        if order == 1:
            low, high = library_range(BoundCos, lo, hi)
        else:
            sin_low, sin_high = library_range(BoundSin, lo, hi)
            low, high = -sin_high, -sin_low
    else:
        if kind == 'tanh':
            stationary = ((0.,) if order == 1 else
                          (-math.atanh(1 / math.sqrt(3)), math.atanh(1 / math.sqrt(3))))
        elif kind == 'sigmoid':
            stationary = ((0.,) if order == 1 else
                          (-math.log(2 + math.sqrt(3)), math.log(2 + math.sqrt(3))))
        elif kind == 'gelu':
            stationary = ((-math.sqrt(2), math.sqrt(2)) if order == 1
                          else (-2., 0., 2.))
        else:
            raise NotImplementedError(kind)
        candidates = [lo, hi] + [
            torch.full_like(lo, value).clamp(min=lo, max=hi) for value in stationary]
        values = activation_derivative(node, torch.stack(candidates, -1), order)
        low, high = values.amin(-1), values.amax(-1)
    pad = 128 * torch.finfo(torch.float64).eps * (1 + low.abs() + high.abs())
    return (torch.nextafter(low - pad, torch.full_like(low, -torch.inf)),
            torch.nextafter(high + pad, torch.full_like(high, torch.inf)))


def build_sectors(node, lower, upper, anchor):
    """The sector constraints of an activation layer on `[lower, upper]`.

    Values are relative to the anchor `a` of the quadratic bounds: `sigma(zt) - sigma(a)`.

    Args:
        node: The activation node.
        lower, upper: Preactivation bounds, `[batch, *neuron shape]`.
        anchor: The anchor `a` of the quadratic bounds, `[..., n]`.

    Returns:
        `theorem.general.Sectors` of `[1, batch, n, s]`, or None if the layer uses no sectors.
    """
    count = node.sdp_sector_count()
    if count == 0:
        return None
    batch = lower.shape[0]
    # Anchors and slope ranges, each [batch, *neuron shape, s].
    Z_tilde, A_lower, A_upper = node.sdp_sectors(lower, upper)
    Z_tilde, A_lower, A_upper = (
        value.reshape(batch, -1, count).unsqueeze(0)
        for value in (Z_tilde, A_lower, A_upper))
    A_lower, A_upper = harden_sector_numbers(node, Z_tilde, A_lower, A_upper)
    # sigma(zt) - sigma(a), evaluated as a difference so that two nearly
    # equal float32 numbers are not subtracted.
    values, value_error = centered_activation_difference(
        Z_tilde.float(), anchor.float()[..., None],
        node.sdp_activation_kind)
    return theorem.Sectors(
        Z_tilde, values, A_lower, A_upper, value_error)


def crown_line_slopes(node, spec, lower, upper, start=None):
    """Slopes of the CROWN lines of a layer for the objectives of `start`.

    ReLU: the alpha-CROWN lower slopes (`relu_alpha_line_slopes`) or CROWN's, and the chord.
    Smooth: the operator's `bound_relax` with the alpha of `start` where the node has it.

    Args:
        node: The activation node.
        spec: Number of objectives.
        lower, upper: Preactivation bounds, `[batch, *neuron shape]`.
        start: The start node whose alpha is used; None for the lines without alpha.

    Returns:
        `(P_lower, P_upper)`, each `[spec, batch, n]`.
    """
    if node.sdp_activation_kind == 'relu':
        lines = None if start is None else relu_alpha_line_slopes(node, start, lower, upper, spec)
        if lines is None:
            lines = tuple(value.unsqueeze(0).expand(spec, -1, -1)
                          for value in relu_line_slopes(node, lower, upper))
        return lines

    with_alpha = start is not None and start in (getattr(node, 'alpha', None) or {})
    stage = node.opt_stage
    try:
        if with_alpha:
            node.opt_reuse()
            node._start = start
        else:
            node.opt_stage = None
        node.bound_relax(node.inputs[0], init=True, dim_opt=spec if with_alpha else None)
    finally:
        node.opt_stage = stage

    def select(value):
        if value.ndim == node.inputs[0].lower.ndim:
            # Without alpha the lines are [batch, *neuron shape], the same
            # for every objective.
            value = value.unsqueeze(0)
        else:
            # With alpha they are [side, spec, batch, *neuron shape]; side 0
            # belongs to the lower bound of the objectives.
            value = value[0]
        return value.expand(spec, *value.shape[1:]).reshape(
            spec, value.shape[1], -1).detach()
    return select(node.lw), select(node.uw)


def relu_alpha_line_slopes(node, start, lower, upper, spec):
    """The ReLU lines with the lower slopes alpha-CROWN optimized for `start`.

    Read from `node.alpha[start][0]` as `BoundRelu._backward_relaxation` does, over the whole
    layer and fixed on stable neurons. As pair 0 they start split-PDHG at the alpha-CROWN bound
    with the same relaxation: any slope in `[0, 1]` combines the two lower sides of the triangle.

    Returns:
        `(P_lower, P_upper)`, each `[spec, batch, n]`; None without dense alpha for `start`.
    """
    alpha = (getattr(node, 'alpha', None) or {}).get(start)
    lookup = (getattr(node, 'alpha_lookup_idx', None) or {}).get(start)
    if alpha is None or lookup is not None or getattr(node, 'leaky_alpha', 0) != 0:
        return None
    value = alpha[0].detach()
    if value.shape[0] != spec or value.shape[1] != lower.shape[0]:
        return None
    if node.alpha_indices is not None:
        value = node.reconstruct_full_alpha(
            value, value.shape[:-1] + node.shape, node.alpha_indices)
    value = value.reshape(spec, *lower.shape)
    slope, _, _ = node._relu_mask_alpha(lower, upper, value, None)
    chord = relu_line_slopes(node, lower, upper)[1]
    return slope.reshape(spec, lower.shape[0], -1).float(), chord.unsqueeze(0).expand(spec, -1, -1)


def polynomial_shapes(node, lower, upper, line_slopes, plane_count=0):
    """Curvature and slope of every quadratic bound pair, in the order of the module docstring.

    Args:
        node: The activation node.
        lower, upper: Preactivation bounds, `[batch, *neuron shape]`.
        line_slopes: The CROWN slopes `(P_lower, P_upper)`, each `[spec, batch, n]`.
        plane_count: Number of extra lines, with slopes at the Chebyshev points of the range of
            `sigma'`.

    Returns:
        `(C_lower, P_lower, C_upper, P_upper)`, each `[spec, batch, n, q]`; the spec axis has
        length one without CROWN lines (`node.sdp_crown_pair` False).
    """
    line_lower, line_upper = line_slopes
    spec, batch, neurons = line_lower.shape
    zeros = torch.zeros_like(line_lower).unsqueeze(-1)
    if not node.sdp_crown_pair:
        # Nothing depends on the objective.
        spec, zeros = 1, zeros[:1]

    def per_objective(value):
        # [batch, *neuron shape, k] -> [spec, batch, n, k]
        return value.reshape(1, batch, neurons, value.shape[-1]).expand(
            spec, -1, -1, -1)

    # Extra lines: slopes at the Chebyshev points of the range of sigma' on the interval
    # (with a slope outside it a line touches sigma only at an end).
    if plane_count:
        low, high = derivative_range(node, lower.flatten(1), upper.flatten(1))
        if plane_count == 1:
            fractions = torch.full(
                (1,), .5, device=lower.device, dtype=torch.float64)
        else:
            fractions = .5 - .5 * torch.cos(torch.linspace(
                0, math.pi, plane_count, device=lower.device,
                dtype=torch.float64))
        planes = (low[..., None] + (high - low)[..., None] * fractions).float()
        planes = per_objective(planes)
    else:
        planes = zeros[..., :0]

    # Lines the activation always has, lower and upper slopes
    # [batch, n, k] (ReLU: the lower sides of its triangle with the chord).
    pairs = node.sdp_activation_line_pairs(lower, upper)
    if pairs is None:
        pair_lower = pair_upper = zeros[..., :0]
    else:
        pair_lower, pair_upper = (per_objective(value) for value in pairs)

    # Quadratic bounds of the activation: curvature D and slope P of the
    # lower and of the upper bound, each [batch, *neuron shape, count].
    (C_lower, slope_lower, _, C_upper, slope_upper,
     _) = node.sdp_quadratic_bounds(lower, upper)
    # Lines have no curvature.
    flat = zeros.expand(-1, -1, -1, pair_lower.shape[-1] + planes.shape[-1])

    # [CROWN lines | lines of the activation | extra lines | quadratic bounds | range]
    crown = (zeros, line_lower.unsqueeze(-1), zeros, line_upper.unsqueeze(-1))
    if not node.sdp_crown_pair:
        crown = (zeros[..., :0],) * 4
    return (
        torch.cat((crown[0], flat, per_objective(C_lower), zeros), -1),
        torch.cat((crown[1], pair_lower, planes, per_objective(slope_lower), zeros), -1),
        torch.cat((crown[2], flat, per_objective(C_upper), zeros), -1),
        torch.cat((crown[3], pair_upper, planes, per_objective(slope_upper), zeros), -1))


def certify_quadratic_bounds(node, lower, upper, zhat, shapes):
    """Quadratic bounds with the given shapes that hold on `[lower, upper]`.

    Each intercept is the best valid one, from a rigorous enclosure of the extremum of
    `sigma(z) - .5 C z^2 - P z` on the interval.

    Args:
        node: The activation node.
        lower, upper: Preactivation bounds, `[batch, *neuron shape]`.
        zhat: The anchor, `[..., batch, n]`.
        shapes: `(C_lower, P_lower, C_upper, P_upper)` from `polynomial_shapes`.

    Returns:
        `theorem.general.QuadraticBounds` in the anchored float32 form: anchor `zhat` and
        slope `P + C zhat`.
    """
    kind = node.sdp_activation_kind
    if kind not in SUPPORTED_KINDS:
        raise NotImplementedError(
            f'Polynomial intercepts are not implemented for {kind}.')
    C_lower, slope_lower, C_upper, slope_upper = shapes
    lower, upper = lower.flatten(1), upper.flatten(1)
    anchor = zhat.float()[..., None]
    C_lower, C_upper = C_lower.float(), C_upper.float()
    # Slope at the anchor of .5 C z^2 + P z.
    slope_lower = slope_lower.float() + C_lower * anchor
    slope_upper = slope_upper.float() + C_upper * anchor
    low, high = float32_interval(lower, upper)
    bias_lower, bias_upper = centered_pair_intercepts(
        low[..., None], high[..., None], anchor, C_lower, slope_lower,
        C_upper, slope_upper, kind + '_delta')
    anchor_value, anchor_value_error = activation_anchor(anchor, kind)
    return theorem.QuadraticBounds(
        C_lower, slope_lower, bias_lower,
        C_upper, slope_upper, bias_upper,
        anchor, anchor_value, anchor_value_error)


def tighten_quadratic_bounds(node, lower, upper, quadratic_bounds, *, keep_better=True):
    """The same quadratic bounds with intercepts recomputed on a tighter `[lower, upper]`.

    The better of old and new is kept, unless `keep_better=False` (when the old intercepts may be
    invalid, for example after averaging over objectives in float32).
    """
    kind = node.sdp_activation_kind
    lower, upper = lower.flatten(1), upper.flatten(1)
    p = quadratic_bounds
    low, high = float32_interval(lower, upper)
    bias_lower, bias_upper = centered_pair_intercepts(
        low[..., None], high[..., None], p.anchor, p.C_lower,
        p.P_lower, p.C_upper, p.P_upper, kind + '_delta')
    if keep_better:
        bias_lower = torch.maximum(bias_lower, p.Q_lower)
        bias_upper = torch.minimum(bias_upper, p.Q_upper)
    return p._replace(Q_lower=bias_lower, Q_upper=bias_upper)


def refine_quadratic_bounds(node, lower, upper, quadratic_bounds):
    """What a tighter `[lower, upper]` changes besides the intercepts: the chords of ReLU."""
    if node.sdp_activation_kind == 'relu':
        return relu_chords(lower, upper, quadratic_bounds)
    return quadratic_bounds


def relu_chords(lower, upper, quadratic_bounds):
    """The upper lines of a ReLU layer moved to the chords of narrower intervals.

    The old chord keeps its intercept on a narrower interval, so after a split `z >= 0` the neuron
    would stay loose. Every upper line with curvature 0 and slope in `(0, 1)` gets the chord of
    `[lower, upper]`, the upper side of the convex hull, and its intercept there.
    """
    p = quadratic_bounds
    low, high = float32_interval(lower.flatten(1), upper.flatten(1))
    # [batch, n] -> [..., batch, n, 1], against slopes [spec, batch, n, q]
    chord = relu_chord_slope(low, high).float()[..., None]
    chord_pair = (p.C_upper == 0) & (p.P_upper > 0) & (p.P_upper < 1)
    slope = torch.where(chord_pair, chord.to(p.P_upper), p.P_upper)
    bias = relu_intercepts(low[..., None], high[..., None], p.anchor, slope, 'upper')
    return p._replace(P_upper=slope, Q_upper=bias)


def build_constraints(node, lower, upper, zhat, line_slopes, *,
                      plane_count=0):
    """Build the sectors and quadratic bounds an activation layer starts from.

    Without CROWN lines (ReLU) the lower CROWN slopes become `crown_weight`, the weight of
    `y >= z` (pair 0) in the CROWN lower line.

    Args:
        node: The activation node.
        lower, upper: Preactivation bounds, `[batch, *neuron shape]`.
        zhat: The anchor of the quadratic bounds and sectors, `[..., batch, n]`.
        line_slopes: The CROWN slopes `(P_lower, P_upper)`, each `[spec, batch, n]`.
        plane_count: Number of extra lines (`polynomial_shapes`).

    Returns:
        `(sectors, quadratic_bounds)`; see `build_sectors` and
        `certify_quadratic_bounds`.
    """
    shapes = polynomial_shapes(node, lower, upper, line_slopes, plane_count)
    quadratic_bounds = certify_quadratic_bounds(node, lower, upper, zhat, shapes)
    if not node.sdp_crown_pair:
        quadratic_bounds = quadratic_bounds._replace(
            crown_weight=line_slopes[0].float().clamp(0, 1).unsqueeze(-1))
    sectors = build_sectors(node, lower, upper, zhat)
    return sectors, quadratic_bounds


# ----------------------------------------------------------------------
# Constraints on a narrower interval (branch-and-bound children)
# ----------------------------------------------------------------------
@torch.no_grad()
def interval_pairs(node, lo, hi, middle, layer_center, old):
    """New quadratic bound pairs of a smooth activation on `[lo, hi]`; None for ReLU.

    The pairs are the tangent at the midpoint `m`, the chord, and the curvatures
    `[min f'', max f'']` with slope `f'(m)` at `m`; the intercepts come from
    `repair_centered_intercepts`.

    Args:
        node: The activation node.
        lo, hi, middle: Interval ends and midpoint, float64 `[spec, batch, n]`.
        layer_center: The anchor of the layer (`zhat`).
        old: The current `QuadraticBounds`, whose anchor the new pairs share.

    Returns:
        `QuadraticBounds` with pairs `[spec, batch, n, 3]`, or None for ReLU.
    """
    kind = node.sdp_activation_kind
    if kind == 'relu':
        return None
    center = torch.broadcast_to(layer_center, lo.shape).double()
    tangent = activation_derivative(node, middle, 1)
    width = hi - lo
    value_lo = node.sdp_activation_func(lo)
    value_hi = node.sdp_activation_func(hi)
    chord = torch.where(width > 0, (value_hi - value_lo) / width.clamp_min(1e-300), tangent)
    curvature_low, curvature_high = derivative_range(node, lo, hi, 2)
    # Pairs [tangent | chord | quadratic], in powers of z.
    flat = torch.zeros_like(tangent)
    C_lower = torch.stack((flat, flat, curvature_low), -1)
    C_upper = torch.stack((flat, flat, curvature_high), -1)
    slope_lower = torch.stack((tangent, chord, tangent - curvature_low * middle), -1)
    slope_upper = torch.stack((tangent, chord, tangent - curvature_high * middle), -1)
    zero = torch.zeros_like(slope_lower, dtype=torch.float32)
    candidate = type(old)(
        C_lower=C_lower.float(),
        C_upper=C_upper.float(),
        P_lower=(slope_lower + C_lower * center[..., None]).float(),
        P_upper=(slope_upper + C_upper * center[..., None]).float(),
        Q_lower=zero.clone(),
        Q_upper=zero.clone(),
        anchor=old.anchor,
        anchor_value=old.anchor_value,
        anchor_value_error=old.anchor_value_error,
    )
    return repair_centered_intercepts(
        lo.float(), hi.float(), candidate, layer_center, kind, retain_existing=False
    )


@torch.no_grad()
def sector_slopes(node, lo, hi, anchors):
    """Slope range of sigma from each anchor to the points of `[lo, hi]`, rounded outward.

    An anchor may lie outside the interval: by the mean value theorem the slope is a value of
    `f'` between the two. `lo, hi` are float64 `[spec, batch, n]`, `anchors`
    `[spec, batch, n, s]`.
    """
    lower, upper = derivative_range(
        node,
        torch.minimum(lo[..., None], anchors.double()),
        torch.maximum(hi[..., None], anchors.double()),
    )
    return harden_sector_numbers(node, anchors, lower.float(), upper.float())


@torch.no_grad()
def interval_sector(node, lo, hi, middle, anchor):
    """One new sector on `[lo, hi]`, anchored at the midpoint as float32 stores it.

    Returns `(center, P_lower, P_upper, value, value_error)`, float32
    `[spec, batch, n, 1]`, with `value = sigma(center) - sigma(anchor)`.
    """
    center = middle.float()[..., None]
    lower, upper = derivative_range(
        node,
        torch.minimum(lo[..., None], center.double()),
        torch.maximum(hi[..., None], center.double()),
    )
    lower, upper = harden_sector_numbers(node, center, lower.float(), upper.float())
    value, value_error = centered_activation_difference(center, anchor, node.sdp_activation_kind)
    return center, lower, upper, value, value_error


# ----------------------------------------------------------------------
# Continuing calls: split constraints and spare slots
# ----------------------------------------------------------------------
# Spare quadratic bound pairs per neuron: one for what earlier calls left (merged), three for
# the new tangent, chord and quadratic.
POLYNOMIAL_SLOTS = 4
# Fields of theorem.general.QuadraticBounds with one entry per quadratic bound pair.
PAIR_FIELDS = (
    'C_lower',
    'P_lower',
    'Q_lower',
    'C_upper',
    'P_upper',
    'Q_upper',
)
# Sector fields as named in the stored state, and their names in theorem.general.Sectors.
SECTOR_FIELDS = {
    'sector_Z_tilde': 'Z_tilde',
    'sector_values': 'sigma_Z',
    'sector_A_lower': 'A_lower',
    'sector_A_upper': 'A_upper',
    'sector_value_error': 'sigma_error',
}
# Multipliers of LayerMultipliers with one entry per sector.
SECTOR_MULTIPLIERS = ('Lambda', 'e', 'Omega')


def _with_sector_fields(layer, values):
    """`layer` with the sector fields in `values` (named as in SECTOR_FIELDS) replaced."""
    if not values:
        return layer
    old = layer.constraints.sectors
    return layer.with_sectors(Sectors(**{
        field: values[key] if key in values else (None if old is None else getattr(old, field))
        for key, field in SECTOR_FIELDS.items()}))


def _sector_field(layer, key):
    """The sector field `key` (named as in SECTOR_FIELDS) of `layer`; None without sectors."""
    sectors = layer.constraints.sectors
    return None if sectors is None else getattr(sectors, SECTOR_FIELDS[key])


# ----------------------------------------------------------------------
# 1. Split constraints
# ----------------------------------------------------------------------
def _read_sparse_beta(sparse, coefficient, neurons):
    """The split constraints of one SparseBeta and their multipliers, checked.

    Returns `(loc, sign, threshold, beta)`: the first three `[batch, splits]` for
    `sign (z[loc] - threshold) >= 0`, `beta` `[spec, batch, splits]`.
    """
    loc = sparse.loc.detach().to(coefficient.device).clone()
    sign = sparse.sign.detach().to(coefficient).clone()
    threshold = (
        torch.zeros_like(sign)
        if sparse.bias is None
        else sparse.bias.detach().to(coefficient).clone()
    )
    if loc.shape[0] != coefficient.shape[1]:
        raise ValueError('The SparseBeta batch does not match the SDP objectives.')
    if not bool(((sign == -1) | (sign == 0) | (sign == 1)).all()):
        raise ValueError('Invalid native beta split signs.')
    if not bool(torch.isfinite(threshold).all()) or bool(((loc < 0) | (loc >= neurons)).any()):
        raise ValueError('Invalid native beta split locations or thresholds.')

    beta = sparse.val.detach().to(coefficient).unsqueeze(0)
    beta = torch.broadcast_to(beta, (*coefficient.shape[:2], loc.shape[-1])).clone()
    if not bool(torch.isfinite(beta).all()) or bool((beta < 0).any()):
        raise ValueError('Native beta warm start must be finite and nonnegative.')
    return loc, sign, threshold, beta


def capture_beta(net, problem, coefficient, states=None):
    """Add the split constraints of the domains to the problem.

    Reads the SparseBeta of every split node (`loc`, `sign`, `bias`, `val`, each
    `[batch, splits]`, for `s_j (z_{loc_j} - t_j) >= 0`) into the layer whose preactivation
    the node is; padding has sign 0.

    Args:
        net: The BoundedModule, after `net.get_split_nodes()`.
        problem: The SDP problem.
        coefficient: The objectives, `[spec, batch, ...]`.
        states: Multipliers by layer name; a layer with splits and no entry starts from the
            CROWN multipliers.

    Returns:
        `(problem, states)` with `layer.split_beta_params = (loc, sign, threshold)` and
        `state.split_beta` `[spec, batch, splits]` set.
    """
    # The verifier gives every split node a SparseBeta per batch of domains (accept_beta),
    # with zero splits if it has none; SDP-CROWN reads them in place of beta-CROWN's set_beta.
    if not hasattr(net, 'split_nodes'):
        raise ValueError('Split constraints need net.get_split_nodes() first, as for beta-CROWN.')
    split_nodes = {node.name: node for node in net.split_nodes
                   if getattr(node, 'sparse_betas', None)}
    states = dict(states or {})
    crown_start = None  # multipliers of the CROWN bound, computed if needed
    layers, seen = [], set()
    for layer in problem.layers:
        name = layer.split_layer_name or net[layer.name].inputs[0].name
        node = split_nodes.get(name)
        if node is None:
            layers.append(layer)
            continue
        seen.add(name)
        sparse = node.sparse_betas[0]
        if sparse.loc.shape[-1] == 0:
            # A split node without splits in these domains.
            layers.append(layer)
            continue

        loc, sign, threshold, beta = _read_sparse_beta(
            sparse, coefficient, layer.domain.zhat.shape[-1])
        if layer.name not in states:
            if crown_start is None:
                from ..optimize.split_pdhg import SplitBoundProblem

                start = SplitBoundProblem(problem, coefficient)
                crown_start = start.decode(start.initial)
            states[layer.name] = crown_start[layer.name]
        states[layer.name] = replace(states[layer.name], split_beta=beta)
        layers.append(
            replace(layer, split_layer_name=name, split_beta_params=(loc, sign, threshold))
        )
    if any(
        node.sparse_betas[0].loc.numel() for name, node in split_nodes.items() if name not in seen
    ):
        raise NotImplementedError(
            'Beta splits outside the captured activation chain are unsupported.'
        )
    return replace(problem, layers=tuple(layers)), states


def publish_beta(net, problem, states):
    """Write the optimized multipliers back into the SparseBeta objects, `[batch, splits]`.

    A branch-and-bound domain has one objective: every OR clause is a domain of its own.
    """
    for layer in problem.layers:
        if getattr(layer, 'split_beta_params', None) is None:
            continue
        sparse = net[layer.split_layer_name].sparse_betas[0]
        beta = states[layer.name].split_beta.detach()
        if beta.shape[0] != 1:
            raise NotImplementedError(
                'SparseBeta keeps one beta per split; a domain with several '
                'objectives would need one per objective.')
        sparse.val = beta[0].clone()


# ----------------------------------------------------------------------
# 2. Constraints on the narrowed intervals
# ----------------------------------------------------------------------
def _insert(old, new):
    """`new` entries in front of the last entry of `old` (the range pair)."""
    return torch.cat((old[..., :-1], new, old[..., -1:]), -1)


def _add_interval_pairs(node, layer, state, interval):
    """Insert the pairs of `node.sdp_interval_pairs` on `interval` in front of the range pair.

    `interval` is `(lo, hi, middle)`, float64 `[spec, batch, n]`. The multipliers of the
    new pairs start at 0, added to `state` in place. Returns `(quadratic_bounds, count)`,
    `count` the number of new pairs.
    """
    lo, hi, middle = interval
    old = layer.constraints.quadratic_bounds
    candidate = node.sdp_interval_pairs(lo, hi, middle, layer.domain.zhat, old)
    count = 0 if candidate is None else candidate.P_lower.shape[-1]
    if not count:
        return old, 0
    zero = torch.zeros_like(candidate.P_lower)
    quad_bounds = old._replace(**{
        name: _insert(getattr(old, name), getattr(candidate, name)) for name in PAIR_FIELDS})
    state.Gamma_lower = _insert(state.Gamma_lower, zero)
    state.Gamma_upper = _insert(state.Gamma_upper, zero)
    return quad_bounds, count


def _add_interval_sectors(node, layer, state, interval, anchor):
    """Tighten the sectors of a layer on `interval` and append one at its midpoint.

    `interval` is `(lo, hi, middle)` as for `_add_interval_pairs`, `anchor` that of
    the quadratic bounds. Existing sectors keep their anchors and intersect their slopes with
    those on the interval; `e` is shifted to keep its term. The new sector (if the activation
    has a slot for one) gets multipliers 0. `state` is changed in place.

    Returns:
        `(changes, tightened, added)`: the new sector fields, named as in SECTOR_FIELDS, the
        number of slope entries that became tighter, and the number of sectors appended.
    """
    lo, hi, middle = interval
    shape = lo.shape
    old_sectors = layer.constraints.sectors
    anchors = old_sectors.Z_tilde if old_sectors is not None else state.Gamma_lower[..., :0]
    anchors = torch.broadcast_to(anchors, (*shape, anchors.shape[-1]))
    old_count = anchors.shape[-1]
    changes, tightened = {}, 0
    if old_count:
        # The existing sectors, on the interval.
        lower, upper = node.sdp_sector_slopes(lo, hi, anchors)
        lower = torch.maximum(lower, old_sectors.A_lower)
        upper = torch.minimum(upper, old_sectors.A_upper)
        if bool((lower > upper).any()):
            raise RuntimeError('Inconsistent sector intersection.')
        # `e` multiplies the offset from the middle slope of the sector; the shift keeps
        # e + (middle slope) * Omega.
        old_mid = 0.5 * (old_sectors.A_lower + old_sectors.A_upper)
        new_mid = 0.5 * (lower + upper)
        state.e = (
            state.e.double() + (old_mid.double() - new_mid.double()) * state.Omega.double()
        ).float()
        tightened = int(((lower > old_sectors.A_lower) | (upper < old_sectors.A_upper)).sum())
        changes = {'sector_A_lower': lower, 'sector_A_upper': upper}
    else:
        lower = upper = anchors

    new = node.sdp_interval_sector(lo, hi, middle, anchor) if node.sdp_slot_sectors else None
    if new is None:
        return changes, tightened, 0
    new_center, new_lower, new_upper, relative, relative_error = new

    def append(old_value, new_value):
        old_value = torch.broadcast_to(old_value, (*shape, old_value.shape[-1]))
        return torch.cat((old_value, new_value), -1)

    changes = {
        'sector_Z_tilde': append(anchors, new_center),
        'sector_A_lower': append(lower, new_lower),
        'sector_A_upper': append(upper, new_upper),
    }
    for key, value in (('sector_values', relative), ('sector_value_error', relative_error)):
        previous = _sector_field(layer, key)
        if previous is None:
            if old_count:
                raise ValueError('Missing centered sector metadata.')
            previous = anchors
        changes[key] = append(previous, value)
    for key in SECTOR_MULTIPLIERS:
        previous = getattr(state, key)
        if previous is None:
            previous = anchors
        setattr(state, key, append(previous, torch.zeros_like(new_center)))
    return changes, tightened, 1


@torch.no_grad()
def interval_constraints(net, problem, states, boxes, *, names=None):
    """New quadratic bound pairs, tightened sectors and a new sector on the intervals `boxes`.

    New pairs (`node.sdp_interval_pairs`) go in front of the range pair with multipliers 0.
    Existing sectors keep their anchors and intersect their slopes with those on the interval,
    with `e` shifted to keep its term; a new sector at the midpoint is appended if the
    activation has a slot. The arguments are not changed.

    Args:
        net: The BoundedModule.
        problem: The SDP problem.
        states: Multipliers by layer name.
        boxes: `{activation name: (lower, upper)}`, each `[batch, n]`.
        names: The layers to change; all if None.

    Returns:
        `(problem, states, records)`, `records` one dict of counts per changed layer.
    """
    layers, warm, records = [], {}, []
    for layer in problem.layers:
        if names is not None and layer.name not in names:
            layers.append(layer)
            warm[layer.name] = states[layer.name]
            continue
        node = net[layer.name]
        old = layer.constraints.quadratic_bounds
        state = states[layer.name].clone()
        if old.anchor is None:
            raise ValueError('Child pair candidates require anchored quadratic bounds.')
        if old.C_lower.dtype != torch.float32:
            raise ValueError('Child pair candidates currently target the FP32 SDP path.')
        # Intervals [spec, batch, n].
        shape = state.Gamma_lower.shape[:-1]
        lo, hi = (torch.broadcast_to(v, shape).double() for v in boxes[layer.name])
        middle = lo * 0.5 + hi * 0.5
        if not bool(torch.isfinite(middle).all()) or bool((lo > hi).any()):
            raise ValueError('Finite ordered intervals are required.')

        interval = (lo, hi, middle)
        quad_bounds, count = _add_interval_pairs(node, layer, state, interval)
        changes, tightened, added = _add_interval_sectors(
            node, layer, state, interval, quad_bounds.anchor)
        layers.append(_with_sector_fields(layer.with_quadratic_bounds(quad_bounds), changes))
        warm[layer.name] = state
        records.append({
            'layer': layer.name,
            'added_quadratic_bounds': count,
            'added_sectors': added,
            'tightened_sector_entries': tightened,
        })
    return replace(problem, layers=tuple(layers)), warm, records


@torch.no_grad()
def slot_counts(net, problem):
    """Return `{layer name: (quadratic bound slots, sector slots)}` for a child.

    The slots hold what each activation adds, plus one pair for the merged old ones;
    `(0, 0)` for ReLU.
    """
    counts = {}
    for layer in problem.layers:
        pairs, sectors = net[layer.name].sdp_slot_pairs, net[layer.name].sdp_slot_sectors
        counts[layer.name] = (1 + pairs if pairs or sectors else 0, sectors)
    return counts


def refreshed(slots):
    """The layers that get new constraints in a child: those with slots."""
    return {name for name, (pairs, sectors) in slots.items() if pairs or sectors}


def reserve_slots(problem, states, slots=None):
    """Add empty slots (multipliers 0, so the bound is unchanged) to the state a call stores.

    Per layer with `slots[name] = (pairs, sectors)`: `pairs` copies of the first pair in front
    of the range pair and `sectors` (0 or 1) copies of the first sector at the end; by default
    `POLYNOMIAL_SLOTS` and one. Per-pair and per-sector tensors become `[spec, batch, n, ...]`.
    """
    layers, padded = [], {}
    for layer in problem.layers:
        pair_slots, sector_slots = (slots or {}).get(layer.name, (POLYNOMIAL_SLOTS, 1))
        if not (pair_slots or sector_slots):
            layers.append(layer)
            padded[layer.name] = states[layer.name]
            continue
        state = states[layer.name].clone()
        quad_bounds = layer.constraints.quadratic_bounds
        if quad_bounds.anchor is None or (sector_slots and layer.constraints.sectors is None):
            raise ValueError('Child scalar refresh requires centred pairs and sectors.')
        shape = state.Gamma_lower.shape[:-1]

        # Polynomial pairs.
        pairs = {}
        for name in PAIR_FIELDS:
            value = getattr(quad_bounds, name)
            value = torch.broadcast_to(value, (*shape, value.shape[-1]))
            pairs[name] = _insert(value, value[..., :1].expand(*shape, pair_slots))
        zeros = state.Gamma_lower.new_zeros(*shape, pair_slots)
        state.Gamma_lower = _insert(state.Gamma_lower, zeros)
        state.Gamma_upper = _insert(state.Gamma_upper, zeros)
        if not sector_slots:
            layers.append(layer.with_quadratic_bounds(quad_bounds._replace(**pairs)))
            padded[layer.name] = state
            continue

        # One sector.
        sectors = {}
        for key in SECTOR_FIELDS:
            value = _sector_field(layer, key)
            if value is None:
                raise ValueError('Child scalar refresh requires complete sector metadata.')
            value = torch.broadcast_to(value, (*shape, value.shape[-1]))
            sectors[key] = torch.cat((value, value[..., :1]), -1)
        for key in SECTOR_MULTIPLIERS:
            value = getattr(state, key)
            setattr(state, key, torch.cat((value, torch.zeros_like(value[..., :1])), -1))

        with_pairs = layer.with_quadratic_bounds(quad_bounds._replace(**pairs))
        layers.append(_with_sector_fields(with_pairs, sectors))
        padded[layer.name] = state
    return replace(problem, layers=tuple(layers)), padded


@torch.no_grad()
def _merge_slot_quadratic_bounds(layer, state, boxes, slots=POLYNOMIAL_SLOTS):
    """Merge the quadratic bound pairs in the slots of a layer into one convex combination.

    Per side `gamma' = sum_j gamma_j` and `q' = sum_j gamma_j q_j / gamma'`; the intercept
    gives way by what rounding to float32 moves the bound within distance `r` of the anchor,
    `|dC| r^2 / 2 + |dP| r`. `state` is changed in place.
    """
    quad_bounds = layer.constraints.quadratic_bounds
    # Pairs in front of the slots.
    kept = quad_bounds.C_lower.shape[-1] - slots - 1
    if kept < 1:
        raise ValueError('Missing spare quadratic bound slots.')
    shape = state.Gamma_lower.shape[:-1]
    center = torch.broadcast_to(quad_bounds.anchor[..., 0], shape).double()
    lo, hi = (torch.broadcast_to(v, shape).double() for v in boxes)
    radius = torch.maximum((lo - center).abs(), (hi - center).abs())
    updates = {}
    for side in ('lower', 'upper'):
        gamma = getattr(state, 'Gamma_' + side)
        # 1. Weights of the convex combination (the first slot if all are zero).
        weights = gamma[..., kept:-1].double()
        mass = weights.sum(-1, keepdim=True)
        first_only = torch.zeros_like(weights)
        first_only[..., 0] = 1
        weights = torch.where(mass > 0, weights / mass.clamp_min(1e-300), first_only)

        # 2. The combination, in float64.
        values = [
            getattr(quad_bounds, letter + '_' + side)[..., kept:-1].double()
            for letter in 'CPQ'
        ]
        curvature, slope, bias = [(weights * v).sum(-1) for v in values]

        # 3. Float32 coefficients; the intercept covers their rounding, 128 eps of the terms
        #    and one unit in the last place.
        rounded_C, rounded_slope = curvature.float(), slope.float()
        scale = (
            1
            + 0.5 * (weights * values[0].abs()).sum(-1) * radius.square()
            + (weights * values[1].abs()).sum(-1) * radius
            + (weights * values[2].abs()).sum(-1)
        )
        allowance = (
            0.5 * (rounded_C.double() - curvature).abs() * radius.square()
            + (rounded_slope.double() - slope).abs() * radius
            + 128 * torch.finfo(torch.float64).eps * scale
        )
        is_lower = side == 'lower'
        intercept = (bias - allowance if is_lower else bias + allowance).float()
        intercept = torch.nextafter(
            intercept, torch.full_like(intercept, -torch.inf if is_lower else torch.inf)
        )

        # 4. Kept pairs, the merged pair, the range pair.
        merged = {'C': rounded_C, 'P': rounded_slope, 'Q': intercept}
        for letter, value in merged.items():
            previous = getattr(quad_bounds, letter + '_' + side)
            updates[letter + '_' + side] = torch.cat(
                (previous[..., :kept], value[..., None], previous[..., -1:]), -1
            )
        setattr(
            state,
            'Gamma_' + side,
            torch.cat((gamma[..., :kept], mass.float(), gamma[..., -1:]), -1),
        )
    return layer.with_quadratic_bounds(quad_bounds._replace(**updates)), state


@torch.no_grad()
def refresh_slots(net, problem, states, boxes):
    """Refill the spare slots with constraints for the intervals `boxes`.

    Called once, before the optimization of a continuing call. The quadratic bound slots are
    merged into one pair and `interval_constraints` adds new pairs in the freed ones. A new
    sector is appended behind the sector slot; the slot keeps its old sector where one of its
    multipliers is nonzero and takes the new one otherwise.

    Returns:
        `(problem, states, record)` with shapes unchanged; `record` holds the time taken and
        the counts per layer.
    """
    started = time.monotonic()
    slots = slot_counts(net, problem)
    names = refreshed(slots)

    # 1. Whether the sector slot is in use, and the merged quadratic bound pairs.
    layers, warm, slot_in_use = [], {}, {}
    for layer in problem.layers:
        if layer.name not in names:
            layers.append(layer)
            warm[layer.name] = states[layer.name]
            continue
        state = states[layer.name].clone()
        if slots[layer.name][1]:
            slot_in_use[layer.name] = (
                (state.Lambda[..., -1:] != 0) | (state.e[..., -1:] != 0)
                | (state.Omega[..., -1:] != 0)
            )
        merged, state = _merge_slot_quadratic_bounds(
            layer, state, boxes[layer.name], slots[layer.name][0])
        layers.append(merged)
        warm[layer.name] = state
    merged = replace(problem, layers=tuple(layers))

    # 2. New constraints on the given intervals.
    updated, warm, records = interval_constraints(net, merged, warm, boxes, names=names)

    # 3. One sector slot again: the old entry where it is in use, else the new one.
    layers = []
    for layer in updated.layers:
        if layer.name not in slot_in_use:
            layers.append(layer)
            continue
        keep_old = slot_in_use[layer.name]

        def one_slot(value, keep_old=keep_old):
            selected = torch.where(keep_old, value[..., -2:-1], value[..., -1:])
            return torch.cat((value[..., :-2], selected), -1)

        changes = {key: one_slot(_sector_field(layer, key)) for key in SECTOR_FIELDS}
        state = warm[layer.name]
        for key in SECTOR_MULTIPLIERS:
            setattr(state, key, one_slot(getattr(state, key)))
        layers.append(_with_sector_fields(layer, changes))

    if problem.xhat.is_cuda:
        torch.cuda.synchronize(problem.xhat.device)
    record = {
        'seconds': time.monotonic() - started,
        'layers': records,
        'polynomial_slots': {name: count for name, (count, _) in slots.items()},
        'sector_slots': {name: count for name, (_, count) in slots.items()},
    }
    return replace(updated, layers=tuple(layers)), warm, record
