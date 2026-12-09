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
"""Quadratic bounds of a scalar activation on an interval, and their intercepts.

A bound .5 D t^2 + P t + Q of sigma(a + t) - sigma(a), with anchor a and t = z - a, holds on
[l, u] exactly when Q is at most the minimum (lower bound) or at least the maximum (upper bound)
of the residual sigma(a + t) - sigma(a) - .5 D t^2 - P t. The intercepts are computed in float32
and rounded to the valid side. The shapes (D, P) are chosen per activation: tanh, other smooth
activations, and lines for ReLU.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from functools import lru_cache
from itertools import combinations
from typing import Callable, Iterable, Optional, Sequence
import numpy as np
from torch import Tensor

from .sectors import float32_interval


# ----------------------------------------------------------------------
# 1. Intercepts: anchored float32 form
#
# Bounds on sigma(z) - sigma(a) in powers of t = z - a; the anchor a is `center` in the
# signatures. All arithmetic is float32 with explicit rounding allowances.
# ----------------------------------------------------------------------
@dataclass
class MinimumEnclosure:
    """Result of `minimum_centered`: `lower <= min <= sampled_upper`, float32 tensors.

    Only `lower` is used to build bounds; the other fields tell how tight it is. The fused
    kernel `cuda_kernels.minimum_centered_cuda` fills the same fields.
    """

    # Proven lower bound of the minimum: the intercept.
    lower: torch.Tensor
    # Smallest upper end of the residual intervals of `_value` at the evaluated points.
    sampled_upper: torch.Tensor
    # Smallest lower bound of the cells set aside before the last round (+inf if none).
    discarded_lower: torch.Tensor
    # Largest rounding allowance of one evaluation (the `guard` of `_value`).
    evaluation_guard: torch.Tensor
    # Number of refinement rounds.
    iterations: int


def _next_down(x):
    """The next float below `x`: rounds a lower bound outward."""
    return torch.nextafter(x, torch.full_like(x, -torch.inf))


def _next_up(x):
    """The next float above `x`: rounds an upper bound or an error bound outward."""
    return torch.nextafter(x, torch.full_like(x, torch.inf))


def _gelu_delta(t, center):
    """`GELU(center + t) - GELU(center)` in float32, and a bound on its error.

    With `x = center + t` it is `t Phi(x) + center (Phi(x) - Phi(center))`, the difference of
    `Phi` from `erfc`/`erf` values or Simpson's rule, whichever has the smaller error bound.
    Returns `(value, error)`, assuming `exp`, `erf` and `erfc` accurate to a few ulp.
    """
    # Relative error of one rounded float32 operation, and the smallest normal
    # float32 number (an absolute allowance for results that underflow).
    unit = 2.0**-24
    tiny = torch.finfo(torch.float32).tiny
    x = center + t
    inverse_sqrt2 = 0.7071067811865476
    inverse_sqrt2pi = 0.3989422804014327
    phi_x = torch.exp(-0.5 * x.square()) * inverse_sqrt2pi
    cdf_x = 0.5 * torch.erfc(-x * inverse_sqrt2)

    # 1. Phi(x) - Phi(center) directly, as .5 (a - b): erfc values of the same tail when x and
    #    center have one sign (small numbers), erf values otherwise.
    positive = (x >= 0) & (center >= 0)
    negative = (x <= 0) & (center <= 0)
    a = torch.where(
        positive,
        torch.erfc(center * inverse_sqrt2),
        torch.where(negative, torch.erfc(-x * inverse_sqrt2), torch.erf(x * inverse_sqrt2)),
    )
    b = torch.where(
        positive,
        torch.erfc(x * inverse_sqrt2),
        torch.where(
            negative, torch.erfc(-center * inverse_sqrt2), torch.erf(center * inverse_sqrt2)
        ),
    )
    direct = 0.5 * (a - b)
    # Rounding of the two erfc/erf values (first term) and of their arguments
    # (second term: a relative error e of an argument s changes
    # .5 erfc(s / sqrt 2) by about |s| phi(s) e).
    direct_error = (32 * unit) * (a.abs() + b.abs()) + (8 * unit) * (center.abs() + x.abs()) * (
        torch.exp(-0.5 * center.square()) + torch.exp(-0.5 * x.square())
    ) * inverse_sqrt2pi

    # 2. Phi(x) - Phi(center) as an integral: Simpson's rule with step t / 8,
    #    (t / 24) * sum of weight_i * phi(center + t i / 8), weights
    #    1, 4, 2, 4, 2, 4, 2, 4, 1.
    integral = torch.zeros_like(t)
    sum_abs = torch.zeros_like(t)
    for i in range(9):
        node = center + t * (i / 8)
        phi = torch.exp(-0.5 * node.square()) * inverse_sqrt2pi
        weight = 1 if i in (0, 8) else (4 if i % 2 else 2)
        integral += weight * phi
        # Rounding of phi: the exponential, the square, and the node (times |phi'| = |node| phi).
        error = (32 * unit) * phi * (1 + node.square() + node.abs() * (center.abs() + t.abs()))
        sum_abs += weight * error
    integral = integral * t / 24
    integral_error = sum_abs * t.abs() / 24 + (16 * unit) * integral.abs()

    # 3. Truncation error of Simpson's rule, |t|^5 / (180 8^4) max |phi''''|, with the smallest
    #    and largest |s| between center and x.
    minimum = torch.where(
        (center <= 0) & (x >= 0) | (x <= 0) & (center >= 0),
        torch.zeros_like(x),
        torch.minimum(center.abs(), x.abs()),
    )
    maximum = torch.maximum(center.abs(), x.abs())
    # |phi''''(s)| = |s^4 - 6 s^2 + 3| phi(s) <= (S^4 + 6 S^2 + 3) phi(s_min), S the largest
    # |s|: small in the tails; near zero the global bound 3 is smaller.
    fourth = torch.minimum(
        torch.full_like(x, 3.0),
        (maximum.pow(4) + 6 * maximum.square() + 3)
        * torch.exp(-0.5 * minimum.square())
        * inverse_sqrt2pi,
    )
    integral_error += fourth * t.abs().pow(5) / (180 * 8**4) * (1 + 64 * unit)

    # 4. Keep, element by element, the version with the smaller error bound.
    choose_integral = integral_error < direct_error
    cdf_difference = torch.where(choose_integral, integral, direct)
    cdf_error = torch.where(choose_integral, integral_error, direct_error)

    # 5. t Phi(x) + center (Phi(x) - Phi(center)); error: |center| times that of the
    #    difference, plus the rounding of the products and their sum.
    value = t * cdf_x + center * cdf_difference
    error = center.abs() * cdf_error + (64 * unit) * (
        t.abs() * cdf_x.abs() + center.abs() * cdf_difference.abs()
    )
    # The rounding of x = center + t changes x Phi(x) by about |x| phi(x) argument_error
    # (the Simpson points carry their own).
    argument_error = (2 * unit) * (center.abs() + t.abs())
    error += argument_error * (x.abs() + argument_error) * phi_x * (1 + 64 * unit)
    # Rounding of the argument of erfc inside Phi(x) in the product t Phi(x),
    # and an absolute allowance for underflow.
    error += (8 * unit) * t.abs() * x.abs() * phi_x + 16 * tiny
    return value, _next_up(error)


def _value(t, center, D, P, sign, activation):
    """The residual `sign * f(t) - .5 D t^2 - P t` as an interval that contains its exact value.

    `f(t)` is `sigma(center + t)`, or `sigma(center + t) - sigma(center)` with the suffix
    `'_delta'` (a difference formula, accurate for small `t`). Inputs are float32 and exact.
    Returns `(low, high, guard)`: the value minus and plus `guard`, rounded outward.
    """
    unit = 2.0**-24
    tiny = torch.finfo(torch.float32).tiny
    x = center + t
    quadratic = 0.5 * D * t.square()
    linear = P * t
    relative = activation.endswith('_delta')
    kind = activation.removesuffix('_delta')
    # 1. sigma(x) (replaced in step 3 for '_delta'), and the s in e = exp(-s |x|) of step 2.
    if kind == 'tanh':
        f = torch.tanh(x)
        derivative_scale = 2.0
    elif kind == 'sigmoid':
        f = torch.sigmoid(x)
        derivative_scale = 1.0
    elif kind == 'sin':
        f = torch.sin(x)
        derivative_scale = None
    elif kind == 'gelu':
        f = x * 0.5 * torch.erfc(-x * 0.7071067811865476)
        derivative_scale = None
    else:
        raise NotImplementedError(activation)
    # 2. Bound on |sigma'| near x, for the rounding of x = center + t: for tanh and sigmoid at
    #    the smallest |x| the exact sum can have (tight in saturated tails), for sine and GELU
    #    the global bounds 1 and 2.
    argument_error = (2 * unit) * (center.abs() + t.abs()) + tiny
    minabs = (x.abs() - argument_error).clamp_min(0)
    if kind in ('sin', 'gelu'):
        derivative = torch.full_like(x, 1.0 if kind == 'sin' else 2.0)
    else:
        e = torch.exp(-derivative_scale * minabs)
        derivative = 4 * e / (1 + e).square() if kind == 'tanh' else e / (1 + e).square()
    derivative = _next_up(derivative * (1 + 16 * unit))
    # 3. f and its rounding allowance `guard`: 16 units (4 for a library function, the rest
    #    for a few operations), 64 for the difference formulas, which have more.
    if relative and kind == 'gelu':
        f, ferror = _gelu_delta(t, center)
        guard = ferror + (16 * unit) * (f.abs() + quadratic.abs() + linear.abs()) + 16 * tiny
    elif relative and kind == 'sin':
        # sin(center + t) - sin(center) = 2 sin(t / 2) cos(center + t / 2); the rounded
        # argument of the cosine costs at most 2 |sin| argument_error.
        sine = (t * 0.5).sin()
        cosine = (center + t * 0.5).cos()
        f = 2 * sine * cosine
        guard = (
            (64 * unit) * f.abs()
            + 2 * sine.abs() * argument_error
            + (16 * unit) * (quadratic.abs() + linear.abs())
            + 16 * tiny
        )
    elif relative:
        # tanh(xx) - tanh(cc) (for the sigmoid of half arguments, halved). For one sign of cc and
        # xx the closed form below uses expm1 instead of subtracting two numbers near +-1; for
        # opposite signs the plain subtraction does not cancel.
        cc = center if kind == 'tanh' else center * 0.5
        tt = t if kind == 'tanh' else t * 0.5
        xx = cc + tt
        same = ((cc >= 0) & (xx >= 0)) | ((cc <= 0) & (xx <= 0))
        ec = torch.exp(-2 * cc.abs())
        ex = torch.exp(-2 * xx.abs())
        same_value = (
            tt.sign()
            * 2
            * torch.exp(-2 * torch.minimum(cc.abs(), xx.abs()))
            * (-torch.expm1(-2 * tt.abs()))
            / ((1 + ec) * (1 + ex))
        )
        crossing_value = xx.tanh() - cc.tanh()
        scale = 1.0 if kind == 'tanh' else 0.5
        f = scale * torch.where(same, same_value, crossing_value)
        # Rounding of xx: an error d changes the same-sign formula by at most the factor
        # exp(4 d) (exp(2 d) for the sigmoid). Near zero, where the choice of formula is
        # uncertain, and for opposite signs the bound argument_error * derivative is used.
        stable_same = same & (xx.abs() > argument_error)
        argument_guard = torch.where(
            stable_same,
            f.abs() * torch.expm1((4 if kind == 'tanh' else 2) * argument_error),
            argument_error * derivative,
        )
        guard = (
            (64 * unit) * f.abs()
            + (16 * unit) * (quadratic.abs() + linear.abs())
            + argument_guard
            + 16 * tiny
        )
    else:
        # Not anchored: f is sigma(x) from step 1.
        guard = (
            (16 * unit) * (f.abs() + quadratic.abs() + linear.abs())
            + argument_error * derivative
            + 16 * tiny
        )
    # 4. The residual, and the interval rounded outward.
    value = sign * f - quadratic - linear
    guard = _next_up(guard)
    return _next_down(value - guard), _next_up(value + guard), guard


def _cell(left, right, center, D, P, sign, activation):
    """Lower bound of the residual of `_value` on a whole cell `[left, right]` of `t`.

    `r(t) >= min(r(left), r(right)) - M h^2 / 8` on a cell of width `h`, with
    `M = |D| + max |sigma''|` on the cell. Returns `(low, high, guard)`: that bound rounded
    down, the smaller upper end of `r` at the ends, and the larger rounding allowance.
    """
    # The residual at the two ends of the cell, each as an interval.
    lo1, hi1, g1 = _value(left, center, D, P, sign, activation)
    lo2, hi2, g2 = _value(right, center, D, P, sign, activation)
    # The cell in x, widened by the rounding error of center + t, and the
    # smallest and largest |x| on it (the smallest is 0 if it contains 0).
    xlo = center + left
    xhi = center + right
    err = 2 * 2.0**-24 * (center.abs() + torch.maximum(left.abs(), right.abs()))
    xlo = xlo - err
    xhi = xhi + err
    minabs = torch.where(
        (xlo <= 0) & (xhi >= 0), torch.zeros_like(xlo), torch.minimum(xlo.abs(), xhi.abs())
    )
    maxabs = torch.maximum(xlo.abs(), xhi.abs())
    # Bound on |sigma''| on the cell, capped by its global maximum for tanh and sigmoid.
    kind = activation.removesuffix('_delta')
    if kind in ('sin', 'gelu'):
        # 0.79788... = sqrt(2 / pi), the largest |GELU''| (at 0).
        curvature = torch.full_like(xlo, 1.0 if kind == 'sin' else 0.7978845608028654)
    elif kind == 'tanh':
        # |tanh''| = 2 |tanh| sech^2 <= 2 sech^2(minabs) tanh(maxabs);
        # 8e / (1 + e)^2 = 2 sech^2(minabs) with e = exp(-2 minabs).
        e = torch.exp(-2 * minabs)
        curvature = torch.minimum(
            8 * e / (1 + e).square() * maxabs.tanh(), torch.full_like(e, 4 / (3 * math.sqrt(3)))
        )
    else:
        # Sigmoid: |sigma''| = sigma' tanh(|x| / 2) <= sigma'(minabs) tanh(maxabs / 2);
        # e / (1 + e)^2 = sigma'(minabs) with e = exp(-minabs).
        e = torch.exp(-minabs)
        curvature = torch.minimum(
            e / (1 + e).square() * (maxabs * 0.5).tanh(), torch.full_like(e, 1 / (6 * math.sqrt(3)))
        )
    # M, the cell width and M h^2 / 8, each rounded up; the factors
    # 1 + k * unit cover the rounding of the operations in between.
    M = _next_up(D.abs() + curvature * (1 + 32 * 2.0**-24))
    h = _next_up(right - left)
    remainder = _next_up(M * h.square() * 0.125 * (1 + 8 * 2.0**-24))
    return (
        _next_down(torch.minimum(lo1, lo2) - remainder),
        torch.minimum(hi1, hi2),
        torch.maximum(g1, g2),
    )


@torch.no_grad()
def minimum_centered(
    lower, upper, center, D, P, sign=1.0, activation='tanh', *, slots=16, iterations=18
):
    """Bounds on the minimum of the residual of `_value` over `z` in `[lower, upper]`.

    The interval in `t = z - center` is cut into `slots` cells; each of `iterations` rounds
    halves every cell and keeps the `slots` halves with the smallest lower bounds
    (`_cell`). The halves set aside keep their lower bounds, so the result is valid for any
    `slots` and `iterations`.

    Args:
        lower, upper: The interval. All arguments broadcast and are cast to float32 by rounding
            to nearest, so a non-float32 interval must be rounded outward first
            (`constraints.sectors.float32_interval`).
        center: The anchor.
        D, P: Curvature and slope of the quadratic in powers of `t`.
        sign: Sign of `f` in the residual: 1 for a lower bound, -1 for an upper one.
        activation: Activation kind, optionally with the suffix `'_delta'` (`_value`).
        slots, iterations: Cells kept per round, and number of rounds.

    Returns:
        A `MinimumEnclosure` of the broadcast shape.
    """
    values = torch.broadcast_tensors(
        *[
            torch.as_tensor(v, dtype=torch.float32, device=lower.device)
            for v in (lower, upper, center, D, P, sign)
        ]
    )
    lower, upper, center, D, P, sign = values
    if not all(torch.isfinite(v).all() for v in values) or (lower > upper).any():
        raise ValueError('Finite ordered bounds and coefficients are required.')
    # One row per element; the cells of an element lie along the last axis.
    shape = lower.shape
    center, D, P, sign = [v.reshape(-1, 1) for v in (center, D, P, sign)]
    # 1. The interval in t = z - center, ends moved one float outward for the rounded
    #    subtraction. Inner cuts need no care: neighbouring cells share them.
    left = _next_down(lower.reshape(-1, 1) - center)
    right = _next_up(upper.reshape(-1, 1) - center)
    cuts = torch.linspace(0, 1, slots + 1, device=lower.device, dtype=torch.float32)[None]
    cuts = left + (right - left) * cuts
    cuts[:, 0] = left[:, 0]
    cuts[:, -1] = right[:, 0]
    left, right = cuts[:, :-1], cuts[:, 1:]  # [rows, slots]
    # `frozen`: smallest lower bound of the cells set aside so far.
    # `upper_bound`: smallest upper end of the residual seen at a cell end.
    frozen = torch.full_like(left[:, :1], torch.inf)
    upper_bound = torch.full_like(frozen, torch.inf)
    max_guard = torch.zeros_like(frozen)
    # 2. The refinement rounds.
    for _ in range(iterations):
        # Halve every cell: [rows, 2 * slots].
        middle = left * 0.5 + right * 0.5
        left, right = torch.cat((left, middle), -1), torch.cat((middle, right), -1)
        lb, ub, guard = _cell(left, right, center, D, P, sign, activation)
        upper_bound = torch.minimum(upper_bound, ub.amin(-1, keepdim=True))
        max_guard = torch.maximum(max_guard, guard.amax(-1, keepdim=True))
        # Keep the `slots` cells with the smallest lower bounds; the lower bounds of the
        # others go into `frozen`, so no cell is dropped unaccounted.
        ordered, index = lb.sort(-1)
        frozen = torch.minimum(frozen, ordered[:, slots:].amin(-1, keepdim=True))
        index = index[:, :slots]
        left, right = left.gather(-1, index), right.gather(-1, index)
    # 3. The cells that are left, together with those set aside.
    lb, ub, guard = _cell(left, right, center, D, P, sign, activation)
    lower_bound = torch.minimum(frozen, lb.amin(-1, keepdim=True))
    upper_bound = torch.minimum(upper_bound, ub.amin(-1, keepdim=True))
    return MinimumEnclosure(
        lower_bound.reshape(shape),
        upper_bound.reshape(shape),
        frozen.reshape(shape),
        max_guard.reshape(shape),
        iterations,
    )


def relu_intercepts(low, high, anchor, slope, side):
    """Best float32 intercepts `Q` of lines below or above ReLU on `[low, high]`.

    The line is `relu(z) - relu(a) >= P (z - a) + Q` (`side` 'lower') or `<=` ('upper').
    The residual is convex with its kink at zero, so its extremes are at the ends or at zero.
    They are evaluated in float64, widened by a bound on its rounding and rounded outward to
    float32. `low`, `high` and `anchor` are `[..., n, 1]`, `slope` is `[..., n, q]`.
    """
    l, u, a, p = (value.double() for value in (low, high, anchor, slope))
    points = [l, u]
    if side == 'lower':
        points.append(torch.zeros_like(l).clamp(min=l, max=u))
    values, sizes = [], []
    for z in points:
        values.append(z.clamp_min(0) - a.clamp_min(0) - p * (z - a))
        sizes.append(z.clamp_min(0).abs() + a.clamp_min(0).abs()
                     + p.abs() * ((z - a).abs() + z.abs() + a.abs()))
    values = torch.stack(torch.broadcast_tensors(*values), -1)
    sizes = torch.stack(torch.broadcast_tensors(*sizes), -1).amax(-1)
    error = 8 * torch.finfo(torch.float64).eps * sizes
    if side == 'lower':
        exact = values.amin(-1) - error
        result = exact.float()
        return torch.where(result.double() > exact,
                           torch.nextafter(result, torch.full_like(result, -torch.inf)), result)
    exact = values.amax(-1) + error
    result = exact.float()
    return torch.where(result.double() < exact,
                       torch.nextafter(result, torch.full_like(result, torch.inf)), result)


@torch.no_grad()
def centered_pair_intercepts(
    lower, upper, center, C_lower, P_lower, C_upper, P_upper, activation='tanh', **kwargs
):
    """Valid float32 intercepts of pairs of quadratic bounds around an anchor.

    For the shapes in powers of `t = z - center`, `Q_lower` and `Q_upper` satisfy

        .5 C_lower t^2 + P_lower t + Q_lower  <=  f(z)  <=  .5 C_upper t^2 + P_upper t + Q_upper

    on `[lower, upper]`. On CUDA with 16 slots the Triton kernel `minimum_centered_cuda`
    replaces `minimum_centered`; `'relu_delta'` (lines only) uses `relu_intercepts`.

    Args:
        lower, upper, center: The interval and the anchor, `[..., n, 1]`.
        C_lower, P_lower, C_upper, P_upper: The shapes, `[..., n, q]`.
        activation: Activation kind; `f(z) = sigma(z) - sigma(center)` with the suffix
            `'_delta'`, else `f = sigma`.
        **kwargs: `slots` and `iterations` of `minimum_centered`.

    Returns:
        `(Q_lower, Q_upper)`, `[..., n, q]`.
    """
    if activation == 'relu_delta':
        if bool((C_lower != 0).any() or (C_upper != 0).any()):
            raise ValueError('The bounds of ReLU are lines; a curvature must be zero.')
        return (relu_intercepts(lower, upper, center, P_lower, 'lower'),
                relu_intercepts(lower, upper, center, P_upper, 'upper'))
    oracle = minimum_centered
    if lower.is_cuda and kwargs.get('slots', 16) == 16:
        from ..cuda_kernels import minimum_centered_cuda

        oracle = minimum_centered_cuda
    lower_bound = oracle(lower, upper, center, C_lower, P_lower, 1.0, activation, **kwargs)
    # max g = -min(-g): negate the function (sign -1) and the shape.
    upper_bound = oracle(lower, upper, center, -C_upper, -P_upper, -1.0, activation, **kwargs)
    return lower_bound.lower, -upper_bound.lower


@torch.no_grad()
def activation_anchor(center, activation='tanh'):
    """`sigma(center)` in float32 and a bound on its rounding error.

    This is the anchor value `sigma(a)`. The error is a relative allowance (8 units; for GELU
    32 and a term for the rounded `erfc` argument) plus one for underflow; 0 for ReLU. It is
    charged once per neuron (`theorem.general.anchor_term`), not again for every bound
    relative to the anchor. Returns `(value, error)` with the shape of `center`.
    """
    center = center.float()
    if activation == 'relu':
        value = center.clamp_min(0)
        return value, torch.zeros_like(value)
    if activation == 'tanh':
        value = center.tanh()
    elif activation == 'sigmoid':
        value = center.sigmoid()
    elif activation == 'sin':
        value = center.sin()
    elif activation == 'gelu':
        value = center * 0.5 * torch.erfc(-center * 0.7071067811865476)
    else:
        raise NotImplementedError(activation)
    # A relative allowance (8 units; 32 for GELU, which is a product with
    # erfc) and an absolute one for underflow.
    factor = 32 if activation == 'gelu' else 8
    error = (factor * 2.0**-24) * value.abs() + 16 * torch.finfo(torch.float32).tiny
    if activation == 'gelu':
        # 8 unit a^2 phi(a); 0.39894... = 1 / sqrt(2 pi).
        error += (
            (8 * 2.0**-24)
            * center.square()
            * torch.exp(-0.5 * center.square())
            * 0.3989422804014327
        )
    error = _next_up(error)
    return value, error


@torch.no_grad()
def centered_activation_difference(point, center, activation='tanh'):
    """`sigma(point) - sigma(center)` in float32 and a bound on its error.

    Computed without subtracting two nearly equal values: TwoSum recovers the rounding error of
    `t = point - center`, `_value` encloses `sigma(center + t) - sigma(center)`, and the
    error of `t` is charged through a bound on `|sigma'|`. ReLU is exact in float64; only the
    cast to float32 is charged. `activation` has no suffix. Returns `(value, error)`.
    """
    point, center = torch.broadcast_tensors(point.float(), center.float())
    if activation == 'relu':
        exact = point.double().clamp_min(0) - center.double().clamp_min(0)
        value = exact.float()
        error = (value.double() - exact).abs().float()
        error = torch.where(error > 0, torch.nextafter(error, torch.full_like(error, torch.inf)),
                            error)
        return value, error
    # 1. t and the rounding error of the subtraction (TwoSum of point and
    #    -center).
    t = point - center
    bvirtual = t - point
    avirtual = t - bvirtual
    error_t = (point - avirtual) + (-center - bvirtual)
    # 2. Interval that contains sigma(center + t) - sigma(center): the residual
    #    with D = P = 0 and sign = +1.
    zero = torch.zeros_like(t)
    lower, upper, _ = _value(t, center, zero, zero, torch.ones_like(t), activation + '_delta')
    value = lower * 0.5 + upper * 0.5
    # 3. Bound on |sigma'| at the smallest |x| the argument can have, and the
    #    effect of error_t.
    if activation in ('sin', 'gelu'):
        derivative = torch.full_like(point, 1.0 if activation == 'sin' else 2.0)
    else:
        e = torch.exp(
            -(2 if activation == 'tanh' else 1) * (point.abs() - error_t.abs()).clamp_min(0)
        )
        derivative = (4 * e if activation == 'tanh' else e) / (1 + e).square()
    extra = error_t.abs() * derivative * (1 + 16 * 2.0**-24)
    error = _next_up(torch.maximum(value - lower, upper - value) + extra)
    return value, error


@torch.no_grad()
def repair_centered_intercepts(
    lower, upper, bounds, center, activation='tanh', *, retain_existing=True
):
    """Anchored float32 quadratic bounds on `[lower, upper]` for the shapes of `bounds`.

    A plain shape `(C, P)` in powers of `z` gets the slope `P + C a` at `a = center`.

    Args:
        lower, upper, center: The interval and the anchor, `[..., n]`.
        bounds: A `theorem.general.QuadraticBounds` with tensors `[..., n, q]`; if it has
            an anchor, the anchor must equal `center`.
        activation: Activation kind, without suffix.
        retain_existing: With an anchor in `bounds`, keep the better of the old and new
            intercepts; valid only if `[lower, upper]` lies inside the interval of the old ones.

    Returns:
        `bounds` in the anchored float32 form, with `sigma(a)` and its error from
        `activation_anchor`.
    """
    if activation not in ('tanh', 'sigmoid', 'sin', 'gelu', 'relu'):
        raise NotImplementedError(
            'FP32 centered scalar repair supports tanh, sigmoid, sine, exact GeLU and ReLU.'
        )
    center = center.float()[..., None]
    stored = getattr(bounds, 'anchor', None)
    use_stored = stored is not None
    if use_stored:
        old_center, new_center = torch.broadcast_tensors(stored.float(), center)
        if not torch.equal(old_center, new_center):
            raise ValueError('Refreshed centred quadratic bounds must keep their centre.')
    dl, du = bounds.C_lower.float(), bounds.C_upper.float()
    if use_stored:
        pl, pu = bounds.P_lower.float(), bounds.P_upper.float()
    else:
        # Slope of .5 C z^2 + P z at the anchor. Its float32 rounding is harmless: the
        # intercepts below are computed for the rounded shape.
        pl = bounds.P_lower.float() + dl * center
        pu = bounds.P_upper.float() + du * center
    lo, hi = lower.float(), upper.float()
    # A non-float32 interval was cast to nearest: one float32 neighbour outward contains it.
    if lower.dtype != torch.float32:
        lo = torch.nextafter(lo, torch.full_like(lo, -torch.inf))
    if upper.dtype != torch.float32:
        hi = torch.nextafter(hi, torch.full_like(hi, torch.inf))
    ql, qu = centered_pair_intercepts(
        lo[..., None], hi[..., None], center, dl, pl, du, pu, activation + '_delta'
    )
    if retain_existing and use_stored:
        ql = torch.maximum(ql, bounds.Q_lower.float())
        qu = torch.minimum(qu, bounds.Q_upper.float())
    anchor, anchor_error = activation_anchor(center, activation)
    return bounds._replace(
        C_lower=dl,
        C_upper=du,
        anchor=center,
        anchor_value=anchor,
        anchor_value_error=anchor_error,
        P_lower=pl,
        P_upper=pu,
        Q_lower=ql,
        Q_upper=qu,
    )


# ----------------------------------------------------------------------
# 2. Quadratic bounds of tanh
#
# Pairs .5 D x^2 + P x + Q of minimum area (_area_scalar_cached) or tangent to tanh at a
# point c (_tangent_scalar_cached). Scalar float64 code, cached by argument; the tensor
# functions at the end loop over the elements. Only the shape (D, P) comes from the lookup
# table; the intercepts are computed for the requested interval (_repair_scalar_cached).
# ----------------------------------------------------------------------
_DOUBLE_EPS = np.finfo(np.float64).eps
# atanh(1 / sqrt(3)): where tanh''' = 0, i.e. |tanh''| is largest.
_CURVATURE_CRITICAL = math.atanh(1.0 / math.sqrt(3.0))
# 2 / (3 sqrt(3)): the largest |v^3 - v| for v in (-1, 1).
_CUBIC_CRITICAL = 2.0 / (3.0 * math.sqrt(3.0))

# Lookup grid of |midpoint| and half width: step 0.05 up to 20, 0.5 up to 128 (as for the
# sector anchors in constraints/sectors.py). A negative midpoint uses its mirror image (tanh
# is odd); narrower or farther intervals are computed exactly.
_LOOKUP_FINE_STEP = 0.05
_LOOKUP_FINE_LIMIT = 20.0
_LOOKUP_COARSE_STEP = 0.5
_LOOKUP_MAX_COORDINATE = 128.0
_LOOKUP_MIN_HALFWIDTH = 0.5 * _LOOKUP_FINE_STEP
# A tangent point is keyed by its position (c - midpoint) / halfwidth in multiples of 1/256.
_LOOKUP_CENTER_DENOMINATOR = 256


def _quantize_lookup_axis(
    value: float,
    *,
    positive: bool,
) -> Optional[tuple[str, int, float]]:
    """Round `|midpoint|` or (`positive`) the half width of an interval to the lookup grid.

    Returns `(resolution, index, node)`: `'fine'` or `'coarse'`, the grid index and the
    coordinate; or None if the value is not tabulated.
    """
    if not math.isfinite(value) or value < 0.0:
        return None
    if value > _LOOKUP_MAX_COORDINATE:
        return None
    if positive and value < _LOOKUP_MIN_HALFWIDTH:
        # A grid interval of zero width has no normalized form (it divides by
        # the half width). Such narrow intervals are computed exactly.
        return None
    if value <= _LOOKUP_FINE_LIMIT:
        # Round to the nearest multiple of the fine step.
        index = int(math.floor(value / _LOOKUP_FINE_STEP + 0.5))
        node = index * _LOOKUP_FINE_STEP
        if positive and node == 0.0:
            return None
        return "fine", index, node
    # Round to the nearest multiple of the coarse step above the fine limit.
    index = int(math.floor((value - _LOOKUP_FINE_LIMIT) / _LOOKUP_COARSE_STEP + 0.5))
    node = _LOOKUP_FINE_LIMIT + index * _LOOKUP_COARSE_STEP
    if node > _LOOKUP_MAX_COORDINATE:
        return None
    return "coarse", index, node


def _quantize_lookup_center(value: float) -> Optional[tuple[int, float]]:
    """Round the relative position `(c - midpoint) / halfwidth` of a tangent point to 1/256.

    Returns `(index, index / 256)`, or None if it is not finite or outside `[-1, 1]` by more
    than rounding.
    """
    if not math.isfinite(value):
        return None
    allowance = 64.0 * _DOUBLE_EPS
    if value < -1.0 - allowance or value > 1.0 + allowance:
        return None
    value = max(-1.0, min(1.0, value))
    scaled = value * _LOOKUP_CENTER_DENOMINATOR
    # Halves round away from zero (not to even, as round() does), so mirror images get
    # opposite indices.
    index = int(math.copysign(math.floor(abs(scaled) + 0.5), scaled)) if scaled != 0.0 else 0
    index = max(-_LOOKUP_CENTER_DENOMINATOR, min(_LOOKUP_CENTER_DENOMINATOR, index))
    return index, index / float(_LOOKUP_CENTER_DENOMINATOR)


@lru_cache(maxsize=32768)
def _area_cell_shape(midpoint, halfwidth, absolute_tolerance, padding, root_tolerance,
                     max_iterations, max_nodes):
    """Normalized minimum-area shape of the grid cell `midpoint +- halfwidth`; None on failure."""
    try:
        representative = _area_scalar_cached(
            midpoint - halfwidth, midpoint + halfwidth, absolute_tolerance, padding,
            root_tolerance, max_iterations, max_nodes)
        return _normalized_candidate_from_coefficients(representative, midpoint, halfwidth)
    except (ArithmeticError, ValueError, OverflowError, np.linalg.LinAlgError):
        return None


@lru_cache(maxsize=32768)
def _tangent_cell_shape(midpoint, halfwidth, center, padding, root_tolerance):
    """Normalized shape of the pair tangent at `center` on the grid cell; None on failure."""
    try:
        representative = _tangent_scalar_cached(
            midpoint - halfwidth, midpoint + halfwidth, center, padding, root_tolerance)
        return _normalized_candidate_from_coefficients(representative, midpoint, halfwidth)
    except (ArithmeticError, ValueError, OverflowError):
        return None


def _normalized_candidate_from_coefficients(
    coefficients: Sequence[float],
    midpoint: float,
    halfwidth: float,
) -> tuple[float, float, float, float]:
    """Shapes of a pair in `t = (x - m) / h`: `A = .5 D h^2` and `B = h (D m + P)`.

    `coefficients` is `(C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper)`. Returns
    `(A_lower, B_lower, A_upper, B_upper)`, the form the lookup table stores; the intercepts are
    left out, as they are recomputed for the interval the shape is used on.
    """
    C_lower, P_lower, _, C_upper, P_upper, _ = coefficients
    A_lower = 0.5 * C_lower * halfwidth * halfwidth
    B_lower = halfwidth * (C_lower * midpoint + P_lower)
    A_upper = 0.5 * C_upper * halfwidth * halfwidth
    B_upper = halfwidth * (C_upper * midpoint + P_upper)
    candidate = (A_lower, B_lower, A_upper, B_upper)
    if not all(math.isfinite(value) for value in candidate):
        raise ArithmeticError("Nonfinite normalized lookup candidate.")
    return candidate


def _physical_candidate_from_normalized(
    candidate: Sequence[float],
    midpoint: float,
    halfwidth: float,
    reflected: bool,
) -> tuple[float, float, float, float]:
    """Normalized shapes back to curvature and slope: `D = 2 A / h^2`, `P = B / h - D m`.

    With `reflected` the shapes are of the mirror image of the interval (tanh is odd), so the
    lower shape is `(-A_upper, B_upper)` and the upper one `(-A_lower, B_lower)`. Returns
    `(C_lower, P_lower, C_upper, P_upper)`.
    """
    A_lower, B_lower, A_upper, B_upper = candidate
    if reflected:
        # Swap the two bounds and negate A: -(A t^2 - B t) = -A t^2 + B t.
        A_lower, B_lower, A_upper, B_upper = (-A_upper, B_upper, -A_lower, B_lower)
    inverse_h = 1.0 / halfwidth
    C_lower = 2.0 * A_lower * inverse_h * inverse_h
    P_lower = B_lower * inverse_h - C_lower * midpoint
    C_upper = 2.0 * A_upper * inverse_h * inverse_h
    P_upper = B_upper * inverse_h - C_upper * midpoint
    result = (C_lower, P_lower, C_upper, P_upper)
    if not all(math.isfinite(value) for value in result):
        raise ArithmeticError("Nonfinite physical lookup candidate.")
    return result


# --- Scalar helpers: tanh, its Taylor series, root search ----------------
def _polyval(coefficients: Sequence[float], value: float) -> float:
    """Evaluate a polynomial at `value`; coefficients from the highest power down."""
    result = 0.0
    for coefficient in coefficients:
        result = result * value + float(coefficient)
    return result


def _tanh_prime(value: float) -> float:
    """`tanh'(x) = sech^2(x)`, computed as `4 e / (1 + e)^2`, `e = exp(-2 |x|)`.

    Unlike `1 - tanh(x)^2` it keeps full relative accuracy for large `|x|`.
    """
    exponential = math.exp(-2.0 * abs(value))
    return 4.0 * exponential / (1.0 + exponential) ** 2


def _tanh_second(value: float) -> float:
    """`tanh''(x) = -2 tanh(x) sech^2(x)`."""
    return -2.0 * math.tanh(value) * _tanh_prime(value)


def _tanh_series(center: float) -> np.ndarray:
    """Taylor coefficients `a_n = tanh^(n)(center) / n!` for `n = 0 .. 20`, an array of 21.

    From `tanh' = 1 - tanh^2`: `(n + 1) a_{n+1} = - sum_{j=0}^{n} a_j a_{n-j}`. The callers
    use it for displacements up to 0.1, far inside its radius of convergence (at least `pi / 2`).
    """
    coefficients = np.zeros(21, dtype=np.float64)
    coefficients[0] = math.tanh(center)
    coefficients[1] = _tanh_prime(center)
    for n in range(1, 20):
        coefficients[n + 1] = -sum(coefficients[j] * coefficients[n - j] for j in range(n + 1)) / (
            n + 1
        )
    return coefficients


def _centered_function(
    normalized: float, midpoint: float, halfwidth: float, series: np.ndarray
) -> float:
    """`F(t) = tanh(m + h t) - tanh(m) - tanh'(m) h t`: tanh minus its tangent at the midpoint.

    For `|h t| <= 0.1` it is evaluated from the Taylor series (`series`, `_tanh_series`
    at `m`), without subtracting nearly equal numbers.
    """
    displacement = halfwidth * normalized
    if abs(displacement) <= 0.1:
        # series[:1:-1] is a_20, ..., a_2: the polynomial a_2 + a_3 d + ...
        return displacement * displacement * _polyval(series[:1:-1], displacement)
    return math.tanh(midpoint + displacement) - series[0] - series[1] * displacement


def _centered_derivative(
    normalized: float, midpoint: float, halfwidth: float, series: np.ndarray
) -> float:
    r"""`dF/dt = h (tanh'(m + h t) - tanh'(m))` for `F` of `_centered_function`.

    For `|d| = |h t| <= 0.1` from the series: `h d (2 a_2 + 3 a_3 d + ...)`.
    """
    displacement = halfwidth * normalized
    if abs(displacement) <= 0.1:
        # h * d * sum_{n=2}^{20} n a_n d^(n-2)
        coefficients = [n * series[n] for n in range(2, 21)]
        return halfwidth * displacement * _polyval(coefficients[::-1], displacement)
    return halfwidth * (_tanh_prime(midpoint + displacement) - series[1])


def _bisect_sign_root(
    function: Callable[[float], float],
    left: float,
    right: float,
    tolerance: float,
    max_iterations: int = 100,
) -> float:
    """A zero of `function` in `[left, right]`, whose end values differ in sign, by bisection.

    Stops when the bracket is at most `tolerance` wide or after `max_iterations` halvings.
    """
    f_left = function(left)
    f_right = function(right)
    if f_left == 0.0:
        return left
    if f_right == 0.0:
        return right
    if not ((f_left < 0.0 < f_right) or (f_right < 0.0 < f_left)):
        raise ValueError("Root interval does not bracket a sign change.")
    for _ in range(max_iterations):
        midpoint = 0.5 * left + 0.5 * right
        f_midpoint = function(midpoint)
        if f_midpoint == 0.0 or right - left <= tolerance:
            return midpoint
        if (f_left < 0.0 < f_midpoint) or (f_midpoint < 0.0 < f_left):
            right = midpoint
            f_right = f_midpoint
        else:
            left = midpoint
            f_left = f_midpoint
    return 0.5 * left + 0.5 * right


def _unique_sorted(values: Iterable[float], tolerance: float = 0.0) -> list[float]:
    """Sorted finite values; one within `tolerance` above the last kept value is dropped."""
    values = sorted(float(value) for value in values if math.isfinite(value))
    result: list[float] = []
    for value in values:
        if not result or value - result[-1] > tolerance:
            result.append(value)
    return result


def _monotone_roots(
    function: Callable[[float], float], knots: Sequence[float], tolerance: float
) -> list[float]:
    """Zeros of `function`, given `knots` between which it is monotone.

    Returns the knots where it is zero up to rounding and one bisection root for every sign
    change, sorted and without duplicates.
    """
    knots = _unique_sorted(knots)
    values = [function(knot) for knot in knots]
    # Knots that are zeros themselves (up to 64 rounding units).
    roots = [
        knot
        for knot, value in zip(knots, values)
        if abs(value) <= 64.0 * _DOUBLE_EPS * (1.0 + abs(knot))
    ]
    for left, right, f_left, f_right in zip(knots[:-1], knots[1:], values[:-1], values[1:]):
        if (f_left < 0.0 < f_right) or (f_right < 0.0 < f_left):
            roots.append(_bisect_sign_root(function, left, right, tolerance))
    return _unique_sorted(roots, tolerance * 0.25)


def _cubic_roots_in_unit_interval(offset: float) -> list[float]:
    """Roots in (-1, 1) of the cubic `v^3 - v - offset = 0`.

    With `v = tanh(x)`, `tanh''(x) = 2 (v^3 - v)`: the roots are the values of tanh where
    `tanh''(x) = 2 offset`. There are none if `|offset| > 2 / (3 sqrt(3))`; otherwise the
    trigonometric formula gives three real roots.
    """
    # A little above the critical value is accepted, for rounding; the ratio
    # is then clipped to 1.
    allowance = 64.0 * _DOUBLE_EPS
    if abs(offset) > _CUBIC_CRITICAL + allowance:
        return []
    ratio = max(-1.0, min(1.0, offset / _CUBIC_CRITICAL))
    theta = math.acos(ratio) / 3.0
    roots = []
    for index in range(3):
        root = 2.0 / math.sqrt(3.0) * math.cos(theta + 2.0 * math.pi * index / 3.0)
        if -1.0 < root < 1.0:
            roots.append(root)
    return _unique_sorted(roots, 128.0 * _DOUBLE_EPS)


# --- Intercepts for a given shape -----------------------------------------
def _quadratic_residual_extrema(
    lower: float, upper: float, D: float, P: float, root_tolerance: float
) -> tuple[float, float, float, float]:
    """Minimum and maximum of `r(x) = tanh(x) - .5 D x^2 - P x` on `[lower, upper]`.

    They lie at an end or at a zero of `r'`, which is monotone between the zeros of `r''`
    (`_cubic_roots_in_unit_interval`). Returns `(minimum, maximum, argmin, argmax)`.
    """
    # Knots: the ends and the zeros of r'' inside the interval.
    knots = [lower, upper]
    for value in _cubic_roots_in_unit_interval(0.5 * D):
        point = math.atanh(value)
        if lower < point < upper:
            knots.append(point)
    knots = _unique_sorted(knots)

    def derivative(x):
        return _tanh_prime(x) - D * x - P

    candidates = list(knots)
    candidates.extend(_monotone_roots(derivative, knots, root_tolerance))
    candidates = _unique_sorted(candidates, root_tolerance * 0.1)
    values = [math.tanh(x) - 0.5 * D * x * x - P * x for x in candidates]
    lower_index = int(np.argmin(values))
    upper_index = int(np.argmax(values))
    return (
        values[lower_index],
        values[upper_index],
        candidates[lower_index],
        candidates[upper_index],
    )


def _coefficient_padding(
    D: float, P: float, Q: float, lower: float, upper: float, requested: float
) -> float:
    """Outward shift of an intercept: `requested + 512 eps (1 + .5 |D| R^2 + |P| R + |Q|)`.

    `eps` is the float64 rounding unit and `R = max(|lower|, |upper|)`. It covers the rounding
    of the evaluation and the finite accuracy of the root search.
    """
    maximum = max(abs(lower), abs(upper))
    scale = 1.0 + 0.5 * abs(D) * maximum**2 + abs(P) * maximum + abs(Q)
    return requested + 512.0 * _DOUBLE_EPS * scale


@lru_cache(maxsize=32768)
def _repair_scalar_cached(
    lower: float,
    upper: float,
    C_lower: float,
    P_lower: float,
    C_upper: float,
    P_upper: float,
    padding: float,
    root_tolerance: float,
) -> tuple[float, float]:
    """Intercepts that make two shapes a lower and an upper bound of tanh on `[lower, upper]`.

    `Q_lower` is the minimum and `Q_upper` the maximum of `tanh(x) - .5 D x^2 - P x`
    (`_quadratic_residual_extrema`), moved outward by `_coefficient_padding`.
    Returns `(Q_lower, Q_upper)`.
    """
    residual_lower, _, _, _ = _quadratic_residual_extrema(
        lower, upper, C_lower, P_lower, root_tolerance
    )
    _, residual_upper, _, _ = _quadratic_residual_extrema(
        lower, upper, C_upper, P_upper, root_tolerance
    )
    lower_padding = _coefficient_padding(C_lower, P_lower, residual_lower, lower, upper, padding)
    upper_padding = _coefficient_padding(C_upper, P_upper, residual_upper, lower, upper, padding)
    return residual_lower - lower_padding, residual_upper + upper_padding


# --- Tangent pair at a point c ---------------------------------------------
#
#     k(x)  =  (tanh(x) - tanh(c) - tanh'(c) (x - c)) / (x - c)^2,    k(c) = tanh''(c) / 2.
#
# tanh(c) + tanh'(c) (x - c) + C / 2 (x - c)^2 is a lower bound on [l, u] for C / 2 = min k and an
# upper bound for C / 2 = max k: the tightest pair with the value and slope of tanh at c.
def _k(value: float, center: float, series: np.ndarray) -> float:
    """`k(x)` at `x = value`; from the Taylor series for `|value - center| <= 0.1`."""
    displacement = value - center
    if abs(displacement) <= 0.1:
        return _polyval(series[:1:-1], displacement)
    return ((math.tanh(value) - series[0]) / displacement - series[1]) / displacement


def _k_numerator(value: float, center: float, series: np.ndarray) -> float:
    """`n(x) = (x - c) (tanh'(x) + tanh'(c)) - 2 (tanh(x) - tanh(c))`.

    The numerator of `k'(x) = n(x) / (x - c)^3`, so its zeros are the stationary points of
    k. For `|x - c| <= 0.1` from the series.
    """
    displacement = value - center
    if abs(displacement) <= 0.1:
        coefficients = [(n - 2) * series[n] for n in range(3, 21)]
        return displacement**3 * _polyval(coefficients[::-1], displacement)
    return displacement * (_tanh_prime(value) + series[1]) - 2.0 * (math.tanh(value) - series[0])


def _k_numerator_prime(value: float, center: float, series: np.ndarray) -> float:
    """`n'(x) = tanh'(c) - tanh'(x) + (x - c) tanh''(x)` (series for `|x - c| <= 0.1`)."""
    displacement = value - center
    if abs(displacement) <= 0.1:
        coefficients = [n * (n - 2) * series[n] for n in range(3, 21)]
        return displacement**2 * _polyval(coefficients[::-1], displacement)
    return series[1] - _tanh_prime(value) + displacement * _tanh_second(value)


@lru_cache(maxsize=32768)
def _tangent_scalar_cached(
    lower: float, upper: float, center: float, padding: float, root_tolerance: float
) -> tuple[float, float, float, float, float, float]:
    """The tightest pair of quadratic bounds of tanh that touch it at `center`.

    `C` is twice the extremes of `k` on `[lower, upper]` (the comment above `_k`),
    found at the ends, at `center` or at zeros of `n`; `root_tolerance` is relative to the
    width. Returns `(C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper)`.
    """
    series = _tanh_series(center)
    tolerance = max(
        root_tolerance * (upper - lower),
        4.0 * _DOUBLE_EPS * max(1.0, abs(lower), abs(upper)),
    )
    # 1. Zeros of n', which is monotone between the zeros of n'' (center and
    #    +-atanh(1 / sqrt(3))) that lie in the interval.
    knots = [lower, upper, center, -_CURVATURE_CRITICAL, _CURVATURE_CRITICAL]
    knots = [value for value in knots if lower <= value <= upper]
    def numerator(x):
        return _k_numerator(x, center, series)

    def numerator_prime(x):
        return _k_numerator_prime(x, center, series)

    numerator_prime_roots = _monotone_roots(numerator_prime, knots, tolerance)
    # 2. Zeros of n, between the zeros of n'.
    numerator_roots = _monotone_roots(
        numerator, _unique_sorted([lower, upper, center, *numerator_prime_roots]), tolerance)
    # 3. The range of k over all candidates for an extremum.
    candidates = _unique_sorted([lower, upper, center, *numerator_roots])
    values = [_k(x, center, series) for x in candidates]
    k_min = min(values)
    k_max = max(values)

    # 4. The two bounds in powers of x; series[0] = tanh(c), series[1] = tanh'(c).
    slope = series[1]
    value = series[0]
    C_lower = 2.0 * k_min
    P_lower = slope - C_lower * center
    Q_lower = value - slope * center + k_min * center * center
    C_upper = 2.0 * k_max
    P_upper = slope - C_upper * center
    Q_upper = value - slope * center + k_max * center * center
    Q_lower -= _coefficient_padding(C_lower, P_lower, Q_lower, lower, upper, padding)
    Q_upper += _coefficient_padding(C_upper, P_upper, Q_upper, lower, upper, padding)
    return C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper


# --- Minimum-area pair -----------------------------------------------------
#
# Solved in t = (x - m) / h in [-1, 1] (midpoint m, half width h) for F(t) / scale: tanh minus
# its tangent at m (_centered_function), scaled to size one. A quadratic is an array
# p = (p0, p1, p2), p0 t^2 + p1 t + p2, with mean p0 / 3 + p2 over [-1, 1]. The area is
# (u - l) scale (mean of the upper - mean of the lower), so the best lower bound has the
# largest mean and the best upper bound the smallest: two linear programs in p.
def _ordinary_coefficients(
    poly: np.ndarray, midpoint: float, halfwidth: float, series: np.ndarray, scale: float
) -> np.ndarray:
    """A normalized quadratic `p` of `F / scale` as `[a, b, c]` in powers of `x` for tanh.

    It undoes the scaling and adds the tangent at the midpoint back:
    `tanh(m) + tanh'(m) (x - m) + scale p((x - m) / h) = a x^2 + b x + c`. The curvature is
    `D = 2 a`.
    """
    quadratic = scale * poly[0] / (halfwidth * halfwidth)
    slope = scale * poly[1] / halfwidth + series[1]
    constant = (
        series[0] + scale * poly[2] - slope * midpoint + quadratic * midpoint * midpoint
    )
    return np.asarray(
        [
            quadratic,
            slope - 2.0 * quadratic * midpoint,
            constant,
        ],
        dtype=np.float64,
    )


def _normalized_residual_extrema(
    poly: np.ndarray,
    midpoint: float,
    halfwidth: float,
    series: np.ndarray,
    scale: float,
    root_tolerance: float,
) -> tuple[float, float, float, float]:
    """Minimum and maximum over `t` in `[-1, 1]` of `F(t) / scale - p(t)`.

    The normalized `_quadratic_residual_extrema`, with knots where
    `tanh''(x) = 2 scale p0 / h^2`. Returns `(minimum, maximum, argmin, argmax)`, in `t`.
    """
    # tanh''(x) = 2 * offset at the knots (_cubic_roots_in_unit_interval
    # returns tanh(x) there); converted from x to t.
    offset = scale * poly[0] / (halfwidth * halfwidth)
    knots = [-1.0, 1.0]
    for value in _cubic_roots_in_unit_interval(offset):
        point = (math.atanh(value) - midpoint) / halfwidth
        if -1.0 < point < 1.0:
            knots.append(point)
    knots = _unique_sorted(knots)
    def derivative(x):
        """d/dt of `F(t) / scale - p(t)`."""
        return (
            _centered_derivative(x, midpoint, halfwidth, series) / scale
            - 2.0 * poly[0] * x
            - poly[1]
        )

    candidates = list(knots)
    candidates.extend(_monotone_roots(derivative, knots, root_tolerance))
    candidates = _unique_sorted(candidates, root_tolerance * 0.1)
    residual = [
        _centered_function(x, midpoint, halfwidth, series) / scale - _polyval(poly, x)
        for x in candidates
    ]
    lower_index = int(np.argmin(residual))
    upper_index = int(np.argmax(residual))
    return (
        residual[lower_index],
        residual[upper_index],
        candidates[lower_index],
        candidates[upper_index],
    )


def _normalized_repair(
    lower_polynomial: np.ndarray,
    upper_polynomial: np.ndarray,
    lower_residual: float,
    upper_residual: float,
    midpoint: float,
    halfwidth: float,
    series: np.ndarray,
    scale: float,
    lower: float,
    upper: float,
    padding: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift two normalized quadratics so that they bound `F / scale` on `[-1, 1]`.

    The extreme residuals (`_normalized_residual_extrema`) are added to the constant terms,
    and each is moved outward by the `_coefficient_padding` of its bound in `x`, divided
    by `scale`. Returns the two shifted quadratics as new arrays `[p0, p1, p2]`.
    """
    lower_polynomial = lower_polynomial.copy()
    upper_polynomial = upper_polynomial.copy()
    lower_coefficients = _ordinary_coefficients(
        lower_polynomial, midpoint, halfwidth, series, scale
    )
    upper_coefficients = _ordinary_coefficients(
        upper_polynomial, midpoint, halfwidth, series, scale
    )
    # _ordinary_coefficients returns the coefficient of x^2; the curvature D
    # is twice that.
    lower_pad = _coefficient_padding(
        2.0 * lower_coefficients[0],
        lower_coefficients[1],
        lower_coefficients[2],
        lower,
        upper,
        padding,
    )
    upper_pad = _coefficient_padding(
        2.0 * upper_coefficients[0],
        upper_coefficients[1],
        upper_coefficients[2],
        lower,
        upper,
        padding,
    )
    lower_polynomial[2] += lower_residual - lower_pad / scale
    upper_polynomial[2] += upper_residual + upper_pad / scale
    return lower_polynomial, upper_polynomial


def _polynomial_mean(poly: np.ndarray) -> float:
    """Mean over `t` in `[-1, 1]` of `p0 t^2 + p1 t + p2`: `p0 / 3 + p2`."""
    return float(poly[0] / 3.0 + poly[2])


def _sampled_lp(
    nodes: np.ndarray,
    values: np.ndarray,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], float, float]:
    """Best quadratic bounds of sampled `values` at `nodes` in `[-1, 1]`, float64 `[N]`.

    Lower: below all values with the largest mean over `[-1, 1]`; upper: above with the smallest.
    Returns `(lower, upper, dual_min, dual_max)`: quadratics `[p0, p1, p2]` that bound the
    nodes only (None if none was found) and the limits on their means from step 1.
    """
    # All triples of node indices, [triples, 3].
    supports = np.asarray(list(combinations(range(nodes.size), 3)), dtype=np.int64)
    if supports.size == 0:
        return None, None, math.inf, -math.inf
    # 1. Quadrature weights of every triple (mean of q = sum w_i q(x_i) for every quadratic q);
    #    keep the nonnegative ones. Such a triple gives `dual`, the mean of its interpolant: an
    #    upper limit for the mean of any lower bound, a lower one for any upper bound.
    x1, x2, x3 = (nodes[supports[:, index]] for index in range(3))
    w1 = (1.0 / 3.0 + x2 * x3) / ((x1 - x2) * (x1 - x3))
    w2 = (1.0 / 3.0 + x1 * x3) / ((x2 - x1) * (x2 - x3))
    w3 = 1.0 - w1 - w2
    keep = np.minimum(np.minimum(w1, w2), w3) >= -64.0 * _DOUBLE_EPS
    supports = supports[keep]
    w1, w2, w3 = w1[keep], w2[keep], w3[keep]
    if supports.size == 0:
        return None, None, math.inf, -math.inf
    # 2. The quadratic through the three values (Newton's divided
    #    differences, then powers of t) and its mean.
    x1, x2, x3 = (nodes[supports[:, index]] for index in range(3))
    y1, y2, y3 = (values[supports[:, index]] for index in range(3))
    divided_12 = (y2 - y1) / (x2 - x1)
    divided_23 = (y3 - y2) / (x3 - x2)
    quadratic = (divided_23 - divided_12) / (x3 - x1)
    linear = divided_12 - quadratic * (x1 + x2)
    constant = y1 - (quadratic * x1 + linear) * x1
    quadratic_bounds = np.stack((quadratic, linear, constant), axis=-1)
    dual = w1 * y1 + w2 * y2 + w3 * y3
    finite = np.isfinite(quadratic_bounds).all(axis=1) & np.isfinite(dual)
    quadratic_bounds, dual = quadratic_bounds[finite], dual[finite]
    if dual.size == 0:
        return None, None, math.inf, -math.inf

    # 3. The first quadratic, in order of its mean, that satisfies all the
    #    constraints at the nodes up to a tolerance of 1024 rounding units.
    lower_candidate = None
    for index in np.argsort(dual):
        poly = quadratic_bounds[index]
        tolerance = 1024.0 * _DOUBLE_EPS * (1.0 + np.abs(poly).sum() + np.abs(values).max())
        if np.max(np.polyval(poly, nodes) - values) <= tolerance:
            lower_candidate = poly
            break
    upper_candidate = None
    for index in np.argsort(-dual):
        poly = quadratic_bounds[index]
        tolerance = 1024.0 * _DOUBLE_EPS * (1.0 + np.abs(poly).sum() + np.abs(values).max())
        if np.max(values - np.polyval(poly, nodes)) <= tolerance:
            upper_candidate = poly
            break
    return lower_candidate, upper_candidate, float(dual.min()), float(dual.max())


@lru_cache(maxsize=32768)
def _area_scalar_cached(
    lower: float,
    upper: float,
    absolute_tolerance: float,
    padding: float,
    root_tolerance: float,
    max_iterations: int,
    max_nodes: int,
) -> tuple[float, float, float, float, float, float]:
    """The pair of quadratic bounds of tanh on `[lower, upper]` with the smallest area.

    Two closed-form candidates and, if needed, an exchange iteration, each shifted to a valid bound
    before it is compared, so stopping early costs only area. The search stops once the mean gap
    between the bounds is within `absolute_tolerance` of the proven lower limit for any valid
    pair. Returns `(C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper)`.
    """
    midpoint = 0.5 * lower + 0.5 * upper
    halfwidth = 0.5 * (upper - lower)
    if not halfwidth > 0.0 or not math.isfinite(halfwidth):
        raise ValueError("Interval halfwidth must be finite and positive.")
    series = _tanh_series(midpoint)
    # Initial sample points in t: nine equally spaced ones and the points of
    # the three quadrature rules of step 1.
    nodes = np.unique(
        np.concatenate(
            (
                np.linspace(-1.0, 1.0, 9),
                np.asarray([-1.0 / 3.0, 1.0 / 3.0, -1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]),
            )
        )
    )
    # Scale F to size one. The floor 1e-12 avoids a division by zero when F
    # vanishes at all sample points.
    centered = np.asarray([_centered_function(x, midpoint, halfwidth, series) for x in nodes])
    scale = max(1.0e-12, float(np.max(np.abs(centered))))

    def function(x):
        """`F(t) / scale`."""
        return _centered_function(x, midpoint, halfwidth, series) / scale

    def residual_extrema(poly):
        """`_normalized_residual_extrema` of the quadratic `poly`."""
        return _normalized_residual_extrema(
            poly, midpoint, halfwidth, series, scale, root_tolerance)

    def repair(lower_poly, upper_poly, lower_residual, upper_residual):
        """`_normalized_repair` of two quadratics: valid bounds on the whole interval."""
        return _normalized_repair(
            lower_poly, upper_poly, lower_residual, upper_residual, midpoint, halfwidth,
            series, scale, lower, upper, padding)

    # 1. Three quadrature rules with nonnegative weights, exact for quadratics, applied to the
    #    function: limits on the means of any lower and upper bound (as in _sampled_lp).
    dual_values = [
        0.75 * function(-1.0 / 3.0) + 0.25 * function(1.0),
        0.25 * function(-1.0) + 0.75 * function(1.0 / 3.0),
        0.5 * function(-1.0 / math.sqrt(3.0)) + 0.5 * function(1.0 / math.sqrt(3.0)),
    ]
    dual_lower, dual_upper = min(dual_values), max(dual_values)
    best_lower_mean, best_upper_mean = -math.inf, math.inf
    best_lower = np.zeros(3, dtype=np.float64)
    best_upper = np.zeros(3, dtype=np.float64)

    def keep_better(repaired_lower, repaired_upper):
        """Keep each valid bound whose mean beats the best one so far."""
        nonlocal best_lower, best_lower_mean, best_upper, best_upper_mean
        if _polynomial_mean(repaired_lower) > best_lower_mean:
            best_lower = repaired_lower
            best_lower_mean = _polynomial_mean(repaired_lower)
        if _polynomial_mean(repaired_upper) < best_upper_mean:
            best_upper = repaired_upper
            best_upper_mean = _polynomial_mean(repaired_upper)

    def excess():
        """How far the mean distance between the best bounds is above the proven limit.

        In units of tanh; the limit for any valid pair is lowered by a rounding allowance.
        """
        allowance = (
            4096.0
            * _DOUBLE_EPS
            * scale
            * max(1.0, float(np.abs(best_lower).sum()), float(np.abs(best_upper).sum()))
        )
        floor = max(0.0, scale * (dual_upper - dual_lower) - allowance)
        return max(0.0, scale * (best_upper_mean - best_lower_mean) - floor)

    # 2. The two closed-form ('hermite') candidates: value and slope at t = -1/3 and value at
    #    t = 1, and the mirror image.
    extra_nodes: list[float] = []
    for tangent, endpoint in ((-1.0 / 3.0, 1.0), (1.0 / 3.0, -1.0)):
        # value + slope (t - tangent) + quadratic (t - tangent)^2, with `quadratic` chosen to
        # match the function at `endpoint`; then written in powers of t.
        value = function(tangent)
        slope = _centered_derivative(tangent, midpoint, halfwidth, series) / scale
        quadratic = (function(endpoint) - value - slope * (endpoint - tangent)) / (
            endpoint - tangent
        ) ** 2
        candidate = np.asarray(
            [
                quadratic,
                slope - 2.0 * quadratic * tangent,
                value - slope * tangent + quadratic * tangent * tangent,
            ]
        )
        # Shifted down it is a lower candidate, shifted up an upper one; the points of the
        # extreme residuals become sample points if step 3 runs.
        residual_lower, residual_upper, x_lower, x_upper = residual_extrema(candidate)
        keep_better(*repair(candidate, candidate, residual_lower, residual_upper))
        extra_nodes.extend((x_lower, x_upper))

    # 3. The exchange iteration, only if step 2 was not good enough.
    if excess() > absolute_tolerance:
        nodes = np.unique(np.concatenate((nodes, np.asarray(extra_nodes))))
        for _ in range(max_iterations):
            # Best bounds of the sampled values, and the limits they imply.
            values = np.asarray([function(x) for x in nodes])
            raw_lower, raw_upper, new_dual_lower, new_dual_upper = _sampled_lp(nodes, values)
            if raw_lower is None or raw_upper is None:
                break
            dual_lower = min(dual_lower, new_dual_lower)
            dual_upper = max(dual_upper, new_dual_upper)
            # How far each of them is on the wrong side of the function between the sample
            # points, and where; then shifted to bounds on the whole interval.
            lower_residual, _, x_lower, _ = residual_extrema(raw_lower)
            _, upper_residual, _, x_upper = residual_extrema(raw_upper)
            keep_better(*repair(raw_lower, raw_upper, lower_residual, upper_residual))
            if excess() <= absolute_tolerance:
                break
            # Add the two worst points to the sample; stop if they are not new or the sample
            # is too large.
            old_size = nodes.size
            nodes = np.unique(np.concatenate((nodes, [x_lower, x_upper])))
            if nodes.size == old_size or nodes.size > max_nodes:
                break

    # 4. In powers of x. _ordinary_coefficients returns the coefficient of x^2, and D is twice
    #    that.
    lower_coefficients = _ordinary_coefficients(best_lower, midpoint, halfwidth, series, scale)
    upper_coefficients = _ordinary_coefficients(best_upper, midpoint, halfwidth, series, scale)
    return (
        2.0 * lower_coefficients[0],
        lower_coefficients[1],
        lower_coefficients[2],
        2.0 * upper_coefficients[0],
        upper_coefficients[1],
        upper_coefficients[2],
    )


# --- Lookup: shapes from the table, intercepts for the requested interval ---
def _exact_area_shape_with_live_repair(
    lower: float,
    upper: float,
    absolute_tolerance: float,
    padding: float,
    root_tolerance: float,
    max_iterations: int,
    max_nodes: int,
) -> tuple[float, float, float, float, float, float]:
    """The minimum-area pair computed for this interval itself, without the table.

    The intercepts are recomputed by `_repair_scalar_cached`, as for a shape from the table.
    """
    C_lower, P_lower, _, C_upper, P_upper, _ = _area_scalar_cached(
        lower, upper, absolute_tolerance, padding, root_tolerance, max_iterations, max_nodes
    )
    Q_lower, Q_upper = _repair_scalar_cached(
        lower, upper, C_lower, P_lower, C_upper, P_upper, padding, root_tolerance
    )
    return C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper


def _lookup_area_scalar(
    lower: float,
    upper: float,
    absolute_tolerance: float,
    padding: float,
    root_tolerance: float,
    max_iterations: int,
    max_nodes: int,
) -> tuple[float, float, float, float, float, float]:
    """A minimum-area pair for one interval, with the shape from the lookup table.

    The shape of the grid cell (computed and cached on a miss), mirrored for a negative midpoint,
    gets intercepts for the interval itself: valid, though not exactly of minimum area. Intervals
    off the grid and arithmetic errors fall back to the exact computation.
    """
    # 1. Grid cell of the interval.
    midpoint = 0.5 * lower + 0.5 * upper
    halfwidth = 0.5 * upper - 0.5 * lower
    midpoint_node = _quantize_lookup_axis(abs(midpoint), positive=False)
    halfwidth_node = _quantize_lookup_axis(halfwidth, positive=True)

    if midpoint_node is None or halfwidth_node is None:
        return _exact_area_shape_with_live_repair(
            lower, upper, absolute_tolerance, padding, root_tolerance, max_iterations, max_nodes
        )

    # 2. The normalized shape of the cell, from the table or computed now.
    candidate = _area_cell_shape(
        midpoint_node[2], halfwidth_node[2], absolute_tolerance, padding, root_tolerance,
        max_iterations, max_nodes)

    if candidate is None:
        return _exact_area_shape_with_live_repair(
            lower, upper, absolute_tolerance, padding, root_tolerance, max_iterations, max_nodes
        )

    # 3. and 4. The shape on the requested interval, and its intercepts.
    try:
        C_lower, P_lower, C_upper, P_upper = _physical_candidate_from_normalized(
            candidate, midpoint, halfwidth, midpoint < 0.0
        )
        Q_lower, Q_upper = _repair_scalar_cached(
            lower, upper, C_lower, P_lower, C_upper, P_upper, padding, root_tolerance
        )
    except (ArithmeticError, ValueError, OverflowError):
        return _exact_area_shape_with_live_repair(
            lower, upper, absolute_tolerance, padding, root_tolerance, max_iterations, max_nodes
        )
    return C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper


def _exact_tangent_shape_with_live_repair(
    lower: float,
    upper: float,
    center: float,
    padding: float,
    root_tolerance: float,
) -> tuple[float, float, float, float, float, float]:
    """The tangent pair at `center` computed for this interval itself, without the table.

    The intercepts are recomputed by `_repair_scalar_cached`, as for a shape from the table.
    """
    coefficients = _tangent_scalar_cached(lower, upper, center, padding, root_tolerance)
    C_lower, P_lower, _, C_upper, P_upper, _ = coefficients
    Q_lower, Q_upper = _repair_scalar_cached(
        lower, upper, C_lower, P_lower, C_upper, P_upper, padding, root_tolerance
    )
    return C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper


def _lookup_tangent_scalar(
    lower: float,
    upper: float,
    center: float,
    padding: float,
    root_tolerance: float,
) -> tuple[float, float, float, float, float, float]:
    """A tangent pair for one interval, with the shape from the lookup table.

    As `_lookup_area_scalar`, with the relative position of `center` as a third key. The
    shape belongs to a nearby interval and point, so the bounds need not touch tanh at `center`;
    the intercepts computed for the interval itself keep them valid.
    """
    # 1. Grid cell of the interval and of the point of tangency (its sign flipped for a
    #    mirrored interval).
    midpoint = 0.5 * lower + 0.5 * upper
    halfwidth = 0.5 * upper - 0.5 * lower
    relative_center = (center - midpoint) / halfwidth
    reflected = midpoint < 0.0
    canonical_center = -relative_center if reflected else relative_center
    midpoint_node = _quantize_lookup_axis(abs(midpoint), positive=False)
    halfwidth_node = _quantize_lookup_axis(halfwidth, positive=True)
    center_node = _quantize_lookup_center(canonical_center)

    if midpoint_node is None or halfwidth_node is None or center_node is None:
        return _exact_tangent_shape_with_live_repair(lower, upper, center, padding, root_tolerance)

    # 2. The normalized shape of the cell, from the table or computed now
    #    for the grid interval and the grid position of the point.
    candidate = _tangent_cell_shape(
        midpoint_node[2], halfwidth_node[2],
        midpoint_node[2] + center_node[1] * halfwidth_node[2], padding, root_tolerance)

    if candidate is None:
        return _exact_tangent_shape_with_live_repair(lower, upper, center, padding, root_tolerance)

    # 3. and 4. The shape on the requested interval, and its intercepts.
    try:
        C_lower, P_lower, C_upper, P_upper = _physical_candidate_from_normalized(
            candidate, midpoint, halfwidth, reflected
        )
        Q_lower, Q_upper = _repair_scalar_cached(
            lower, upper, C_lower, P_lower, C_upper, P_upper, padding, root_tolerance
        )
    except (ArithmeticError, ValueError, OverflowError):
        return _exact_tangent_shape_with_live_repair(lower, upper, center, padding, root_tolerance)
    return C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper


# --- Tensor interface --------------------------------------------------------
def _validate_tensor_inputs(
    lower: Tensor,
    upper: Tensor,
    center: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor, Optional[Tensor]]:
    """Check the intervals (and the points `center` in them) and broadcast them to one shape.

    Returns `(lower, upper, center)` in the promoted dtype of `lower` and `upper`;
    `center` is None if none was given.
    """
    if not isinstance(lower, Tensor) or not isinstance(upper, Tensor):
        raise TypeError("lower and upper must be torch tensors.")
    if not lower.is_floating_point() or not upper.is_floating_point():
        raise TypeError("lower and upper must have floating dtypes.")
    if lower.device != upper.device:
        raise ValueError("lower and upper must be on the same device.")
    dtype = torch.promote_types(lower.dtype, upper.dtype)
    lower, upper = torch.broadcast_tensors(lower.to(dtype=dtype), upper.to(dtype=dtype))
    if not bool(torch.isfinite(lower).all() and torch.isfinite(upper).all()):
        raise ValueError("Bounds must be finite.")
    if not bool((lower < upper).all()):
        raise ValueError("Require lower < upper elementwise.")
    if center is None:
        return lower, upper, None
    if not isinstance(center, Tensor) or not center.is_floating_point():
        raise TypeError("center must be a floating torch tensor.")
    if center.device != lower.device:
        raise ValueError("center and interval bounds must be on the same device.")
    lower, upper, center = torch.broadcast_tensors(lower, upper, center.to(dtype=dtype))
    if not bool(torch.isfinite(center).all()):
        raise ValueError("center must be finite.")
    if not bool(((lower <= center) & (center <= upper)).all()):
        raise ValueError("Require lower <= center <= upper elementwise.")
    return lower, upper, center


def _validate_count(count: int) -> None:
    """Raise unless the number of pairs `count` is an integer `>= 0` (a bool is rejected)."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an integer.")
    if count < 0:
        raise ValueError("count must be nonnegative.")


def _empty(lower: Tensor):
    """Six empty tensors `[*lower.shape, 0]`: the result for `count = 0`."""
    value = lower.new_empty(*lower.shape, 0)
    return tuple(value.clone() for _ in range(6))


def _validate_numerical_options(
    padding: float,
    root_tolerance: float,
    absolute_tolerance: Optional[float] = None,
    max_iterations: Optional[int] = None,
    max_nodes: Optional[int] = None,
) -> None:
    """Check the numerical options of the tanh routines; ValueError if one is out of range."""
    if not math.isfinite(float(padding)) or padding < 0.0:
        raise ValueError("padding must be finite and nonnegative.")
    if not math.isfinite(float(root_tolerance)) or not 0.0 < root_tolerance < 1.0:
        raise ValueError("root_tolerance must be finite and in (0, 1).")
    if absolute_tolerance is not None and (
        not math.isfinite(float(absolute_tolerance)) or absolute_tolerance < 0.0
    ):
        raise ValueError("absolute_tolerance must be finite and nonnegative.")
    if max_iterations is not None and (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 0
    ):
        raise ValueError("max_iterations must be a nonnegative integer.")
    if max_nodes is not None and (
        isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 3
    ):
        raise ValueError("max_nodes must be an integer of at least three.")


def _cast_coefficients_outward(
    coefficients: np.ndarray,
    lower: Tensor,
    upper: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Float64 coefficients as tensors in the dtype of `lower`, still valid bounds.

    `coefficients` is `[N, 6]`, `(D, P, Q)` of the lower and the upper bound. Each intercept
    moves outward by `.5 |dD| R^2 + |dP| R` for the cast of `D` and `P` (`R` the largest
    `|x|`), by 32 rounding units of the terms, and by one float after its own cast.
    """
    shape = tuple(lower.shape)
    dtype, device = lower.dtype, lower.device
    flat_lower = lower.detach().cpu().double().numpy().reshape(-1)
    flat_upper = upper.detach().cpu().double().numpy().reshape(-1)
    maximum = np.maximum(np.abs(flat_lower), np.abs(flat_upper))

    output = []
    # side -1: the lower bound (columns 0..2), its intercept moves down;
    # side +1: the upper bound (columns 3..5), its intercept moves up.
    for side, offset in ((-1.0, 0), (1.0, 3)):
        C_exact = coefficients[:, offset]
        P_exact = coefficients[:, offset + 1]
        Q_exact = coefficients[:, offset + 2]
        C_tensor = torch.as_tensor(C_exact.reshape(shape)).to(dtype=dtype)
        P_tensor = torch.as_tensor(P_exact.reshape(shape)).to(dtype=dtype)
        # What the cast did to D and P, measured in float64.
        C_cast = C_tensor.double().numpy().reshape(-1)
        P_cast = P_tensor.double().numpy().reshape(-1)
        cast_error = (
            0.5 * np.abs(C_cast - C_exact) * maximum**2 + np.abs(P_cast - P_exact) * maximum
        )
        finfo = torch.finfo(dtype)
        scale = 1.0 + 0.5 * np.abs(C_cast) * maximum**2 + np.abs(P_cast) * maximum + np.abs(Q_exact)
        adjusted_Q = Q_exact + side * (cast_error + 32.0 * float(finfo.eps) * scale)
        Q_tensor = torch.as_tensor(adjusted_Q.reshape(shape)).to(dtype=dtype)
        direction = torch.full_like(Q_tensor, -math.inf if side < 0 else math.inf)
        Q_tensor = torch.nextafter(Q_tensor, direction)
        output.extend((C_tensor.to(device), P_tensor.to(device), Q_tensor.to(device)))
    return tuple(output)  # type: ignore[return-value]


@torch.no_grad()
def _lookup_tanh_quadratic_area(
    lower: Tensor,
    upper: Tensor,
    *,
    absolute_tolerance: float,
    padding: float,
    root_tolerance: float,
    max_iterations: int,
    max_nodes: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Tensor form of `_lookup_area_scalar`, cast back with outward rounding."""
    lower, upper, _ = _validate_tensor_inputs(lower, upper)
    flat = [value.detach().cpu().double().numpy().reshape(-1) for value in (lower, upper)]
    coefficients = np.empty((flat[0].size, 6), dtype=np.float64)
    for index, (l, u) in enumerate(zip(*flat)):
        coefficients[index] = _lookup_area_scalar(
            float(l),
            float(u),
            float(absolute_tolerance),
            float(padding),
            float(root_tolerance),
            int(max_iterations),
            int(max_nodes),
        )
    return _cast_coefficients_outward(coefficients, lower, upper)


@torch.no_grad()
def _lookup_tanh_quadratic_given_center(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
    *,
    padding: float,
    root_tolerance: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Tensor form of `_lookup_tangent_scalar`, cast back with outward rounding."""
    lower, upper, center = _validate_tensor_inputs(lower, upper, center)
    assert center is not None
    flat = [value.detach().cpu().double().numpy().reshape(-1) for value in (lower, upper, center)]
    coefficients = np.empty((flat[0].size, 6), dtype=np.float64)
    for index, (l, u, c) in enumerate(zip(*flat)):
        coefficients[index] = _lookup_tangent_scalar(
            float(l), float(u), float(c), float(padding), float(root_tolerance)
        )
    return _cast_coefficients_outward(coefficients, lower, upper)


@torch.no_grad()
def get_tanh_quadratic_bounds(
    lower: Tensor,
    upper: Tensor,
    count: int,
    *,
    absolute_tolerance: float = 1.0e-10,
    padding: float = 1.0e-12,
    root_tolerance: float = 1.0e-12,
    max_iterations: int = 80,
    max_nodes: int = 100,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """`count` pairs of quadratic bounds of tanh on `[lower, upper]`, along a new last axis.

    BoundTanh's `sdp_activation_quadratic_bounds`. Pair 0 has the smallest area between its
    bounds; pair `i >= 1` touches tanh at `lower + (i / count) (upper - lower)`. The shapes
    are those of a nearby interval from the lookup table (this costs tightness, never validity);
    the intercepts are computed in float64 on the CPU and cast back with outward rounding.

    Args:
        lower, upper: Intervals of any shape, `lower < upper`.
        count: Number of pairs; with 0, six empty tensors `[*shape, 0]` are returned.
        absolute_tolerance, max_iterations, max_nodes: Stopping rule of the search for pair 0
            (`_area_scalar_cached`).
        padding: Extra outward shift of the intercepts.
        root_tolerance: Accuracy of the bisections.

    Returns:
        `(C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper)`, each `[*shape, count]` in
        the dtype and on the device of the intervals.
    """
    _validate_count(count)
    _validate_numerical_options(
        padding, root_tolerance, absolute_tolerance, max_iterations, max_nodes
    )
    lower, upper, _ = _validate_tensor_inputs(lower, upper)
    if count == 0:
        return _empty(lower)  # type: ignore[return-value]

    # Pair 0: minimum area.
    first_pair = _lookup_tanh_quadratic_area(
        lower,
        upper,
        absolute_tolerance=absolute_tolerance,
        padding=padding,
        root_tolerance=root_tolerance,
        max_iterations=max_iterations,
        max_nodes=max_nodes,
    )
    pairs = [first_pair]
    # Pairs 1 .. count-1: tangent at equally spaced points inside the interval.
    width = upper - lower
    for index in range(1, count):
        center = lower + (float(index) / float(count)) * width
        pair = _lookup_tanh_quadratic_given_center(
            lower, upper, center, padding=padding, root_tolerance=root_tolerance
        )
        pairs.append(pair)
    # Stack the pairs along a new last axis, coefficient by coefficient.
    return tuple(
        torch.stack([pair[index] for pair in pairs], dim=-1) for index in range(6)
    )  # type: ignore[return-value]


# ----------------------------------------------------------------------
# 3. Quadratic bounds of other smooth activations
#
# From Taylor's theorem, and for the sigmoid from tanh; the signature (lower, upper, count)
# is that of `sdp_activation_quadratic_bounds`.
# ----------------------------------------------------------------------
def _taylor_coefficients(center, value, slope, curvature, *, width, eps, lower_bound):
    """`(C, P, Q)` in powers of z of the expansion at `center`; `Q` moved outward.

    The bound is `value + slope (z - c) + .5 C (z - c)^2`; `Q` moves by `128 eps` times the
    size of the terms, down for a lower bound and up for an upper one.
    """
    p = slope - curvature * center
    q = value - p * center - 0.5 * curvature * center.square()
    scale = (
        1
        + value.abs()
        + (p * center).abs()
        + (0.5 * curvature * center.square()).abs()
        + curvature.abs() * width.square()
    )
    cushion = 128 * eps * scale
    q = q - cushion if lower_bound else q + cushion
    return curvature, p, q


@torch.no_grad()
def taylor_quadratic_bounds(
    lower: Tensor,
    upper: Tensor,
    count: int,
    *,
    func: Callable[[Tensor], Tensor],
    dfunc: Callable[[Tensor], Tensor],
    C_lower: Tensor | float,
    C_upper: Tensor | float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """`count` pairs of quadratic bounds from Taylor's theorem and a bound on `sigma''`.

    If `C_lower <= sigma'' <= C_upper` on `[lower, upper]`, then
    `sigma(c) + sigma'(c) (z - c) + .5 C (z - c)^2` is a lower bound with `C = C_lower`
    and an upper bound with `C = C_upper`, for any `c`. Pair `i` expands around
    `c_i = lower + (i + 1) / (count + 1) (upper - lower)`. The curvatures are moved one float
    outward and each `Q` by 128 rounding units times the size of the terms.

    Args:
        lower, upper: The intervals, of one shape and dtype.
        count: Number of pairs.
        func, dfunc: `sigma` and `sigma'`.
        C_lower, C_upper: Bounds on `sigma''` on the intervals; their validity is up to the
            caller.

    Returns:
        `(C_lower, P_lower, Q_lower, C_upper, P_upper, Q_upper)`, each `[*shape, count]`.
    """
    _validate_count(count)
    if not (torch.is_tensor(lower) and torch.is_tensor(upper)):
        raise TypeError("lower and upper must be tensors.")
    if lower.shape != upper.shape or lower.dtype != upper.dtype:
        raise ValueError("lower and upper must have matching shapes and dtypes.")
    if (
        not lower.is_floating_point()
        or not bool(torch.isfinite(lower).all())
        or not bool(torch.isfinite(upper).all())
    ):
        raise ValueError("quadratic-bound intervals must be finite floating tensors.")
    if bool((lower > upper).any()):
        raise ValueError("quadratic-bound lower endpoints exceed upper endpoints.")
    if count == 0:
        return _empty(lower)  # type: ignore[return-value]

    dl = torch.as_tensor(C_lower, dtype=lower.dtype, device=lower.device)
    du = torch.as_tensor(C_upper, dtype=lower.dtype, device=lower.device)
    dl, du, _ = torch.broadcast_tensors(dl, du, lower)
    if not bool(torch.isfinite(dl).all()) or not bool(torch.isfinite(du).all()):
        raise ValueError("curvature bounds must be finite.")
    if bool((dl > du).any()):
        raise ValueError("lower curvature exceeds upper curvature.")

    # The curvature bounds one float outward in the working dtype; the rounding of sigma(c),
    # sigma'(c) and the arithmetic below is allowed for in Q.
    dl = torch.nextafter(dl, torch.full_like(dl, -torch.inf))
    du = torch.nextafter(du, torch.full_like(du, torch.inf))
    width = upper - lower
    eps = torch.finfo(lower.dtype).eps
    pairs = []
    for index in range(count):
        # Expansion point of this pair, and sigma and sigma' there.
        center = lower + (float(index + 1) / float(count + 1)) * width
        value = func(center)
        slope = dfunc(center)
        pairs.append((
            *_taylor_coefficients(center, value, slope, dl, width=width, eps=eps,
                                  lower_bound=True),
            *_taylor_coefficients(center, value, slope, du, width=width, eps=eps,
                                  lower_bound=False)))

    return tuple(
        torch.stack([pair[item] for pair in pairs], dim=-1) for item in range(6)
    )  # type: ignore[return-value]


@torch.no_grad()
def sigmoid_quadratic_bounds(
    lower: Tensor,
    upper: Tensor,
    count: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """`count` pairs of quadratic bounds of the sigmoid, from those of tanh.

    `sigmoid(z) = (1 + tanh(z / 2)) / 2` turns a bound `.5 D y^2 + P y + Q` of tanh on
    `[lower / 2, upper / 2]` into `.5 (D / 8) z^2 + (P / 4) z + (Q + 1) / 2`. BoundSigmoid
    declares this as its `sdp_activation_quadratic_bounds`; arguments and result as for
    `get_tanh_quadratic_bounds`.
    """
    values = get_tanh_quadratic_bounds(0.5 * lower, 0.5 * upper, count)
    dl, pl, ql, du, pu, qu = values
    # (1 + .5 D (z/2)^2 + P (z/2) + Q) / 2, term by term.
    return (
        dl / 8,
        pl / 4,
        (ql + 1) / 2,
        du / 8,
        pu / 4,
        (qu + 1) / 2,
    )


def symmetric_curvature_provider(func, dfunc, magnitude):
    """A quadratic-bound provider `(lower, upper, count)` for `|sigma''| <= magnitude`.

    It calls `taylor_quadratic_bounds` with the curvatures `[-magnitude, magnitude]`.
    `magnitude` is a number or a function `(lower, upper) -> tensor`; that it is a valid
    bound is up to the caller.
    """
    def provider(lower, upper, count):
        """Taylor bounds with `|sigma''| <= magnitude`; see the enclosing function."""
        bound = magnitude(lower, upper) if callable(magnitude) else magnitude
        return taylor_quadratic_bounds(
            lower,
            upper,
            count,
            func=func,
            dfunc=dfunc,
            C_lower=-bound,
            C_upper=bound,
        )

    return provider


# ----------------------------------------------------------------------
# 4. Lines of ReLU
#
# The hull of ReLU on [l, u] is the triangle with the lower sides y >= 0, y >= z and the chord.
# BoundRelu declares relu_triangle_lines (y >= z | chord) as its `sdp_activation_line_pairs`;
# y >= 0 is the lower end of its range pair. The intercepts are relu_intercepts (section 1).
# ----------------------------------------------------------------------
def relu_chord_slope(low, high):
    """The slope of the chord of ReLU on `[low, high]`, elementwise, float64.

    It is the library's CROWN upper line (`BoundRelu._relu_upper_bound`); the intercept of a
    line is computed for the interval (`relu_intercepts`).
    """
    from ...operators.relu import BoundRelu
    return BoundRelu._relu_upper_bound(low.double(), high.double(), 0.)[0]


def relu_line_slopes(node, lower, upper):
    """CROWN line slopes of the ReLU `node` without alpha, `[batch, n]` each, float32.

    The upper line is the chord; the lower slope is CROWN's initial adaptive one
    (`BoundRelu._relu_lower_bound_init`).
    """
    chord = relu_chord_slope(lower.flatten(1), upper.flatten(1))
    return node._relu_lower_bound_init(chord).float(), chord.float()


def relu_triangle_lines(lower, upper):
    """The ReLU pair besides its range: the lower side `y >= z` of its triangle and the chord.

    Returns the slopes `(P_lower, P_upper)`, `[batch, n, 1]` float32 (1 and the chord), on
    the float32 interval (`constraints.sectors.float32_interval`). The other lower side,
    `y >= 0`, is the lower end of the range pair; with a multiplier on each, any CROWN lower
    line `y >= alpha z` is a combination of them, so no alpha needs to be chosen.
    """
    low, high = float32_interval(lower.flatten(1), upper.flatten(1))
    chord = relu_chord_slope(low, high).float()
    return torch.ones_like(chord).unsqueeze(-1), chord.unsqueeze(-1)
