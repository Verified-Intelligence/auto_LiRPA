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
"""Input set of the network, an L2 ball or an Linf box, and its support function."""

import math

import torch


# ----------------------------------------------------------------------
# The input set and its support function
# ----------------------------------------------------------------------
def root_domain(perturbation, nominal, dtype=torch.float64):
    """Return the input set of a network, `(center, radius, norm)`, from its perturbation.

    norm 2: the ball `|x - nominal|_2 <= eps`, with `center = nominal` and `radius = eps`.
    norm inf: the box `[x_L, x_U]` (else `nominal -+ eps`), with its midpoint as `center`
    (not always `nominal`) and the half widths `[batch, n_x]` as `radius`. The set is
    never rounded inwards: box endpoints are cast outwards and a float32 radius moves one
    float up.

    Args:
        perturbation: The PerturbationLpNorm of the input node.
        nominal: The input value, `[batch, *input shape]`.
        dtype: Working precision of the result.
    """
    norm = float(perturbation.norm)
    if norm == 2:
        radius = torch.as_tensor(perturbation.eps, device=nominal.device, dtype=dtype)
        # A float32 eps may have been rounded down: one float up. A zero radius stays zero.
        if dtype == torch.float32:
            radius = torch.where(
                radius > 0, torch.nextafter(radius, torch.full_like(radius, math.inf)), radius
            )
        return nominal.to(dtype), radius, norm
    if norm != math.inf:
        raise NotImplementedError('Split SDP supports only L2 balls and L-infinity boxes.')
    # 1. The endpoints of the box: explicit ones if given.
    lower, upper = getattr(perturbation, 'x_L', None), getattr(perturbation, 'x_U', None)
    if (lower is None) != (upper is None):
        raise ValueError('Both box endpoints are required.')
    if lower is None:
        # Otherwise nominal -+ eps in the input dtype, as PerturbationLpNorm computes them.
        eps = torch.as_tensor(perturbation.eps, device=nominal.device, dtype=nominal.dtype)
        lower, upper = nominal - eps, nominal + eps
    lower, upper = lower.to(nominal.device), upper.to(nominal.device)
    # 2. In the working precision, endpoints rounded outwards.
    lower, upper = outward_box_cast(lower, upper, dtype)
    if lower.shape != nominal.shape or upper.shape != nominal.shape:
        raise ValueError('Input box endpoints must match the input shape.')
    if not torch.isfinite(lower).all() or not torch.isfinite(upper).all() or (lower > upper).any():
        raise ValueError('Input box endpoints must be finite and ordered.')
    # 3. Centre and half widths: the rounded midpoint may be off the middle, so the
    #    larger of its two distances is taken.
    center = lower * 0.5 + upper * 0.5
    radius = torch.maximum(center - lower, upper - center)
    # In float32, one float up covers the rounding of the subtractions; zero stays zero.
    if dtype == torch.float32:
        radius = torch.where(
            radius > 0, torch.nextafter(radius, torch.full_like(radius, math.inf)), radius
        )
    return center, radius.flatten(1), norm


class RootSupport:
    """The input set centred at zero, as the PDHG iterations use it.

    `D = {d : |d|_2 <= r}` (norm 2) or `D = {d : |d_i| <= r_i}` (norm inf). All pairs
    (objective, input set) share one flat axis of `rows = prod(leading)`, with `leading`
    `(spec, batch)`; `radius` is `[rows, 1]` (ball) or `[rows, n_x]` (box).
    """

    def __init__(self, norm, radius, leading, dimension, *, dtype, device):
        """Broadcast `radius` to `leading` (ball) or `[*leading, dimension]` (box)."""
        self.norm = float(norm)
        self.dimension = dimension
        value = torch.as_tensor(radius, dtype=dtype, device=device)
        if self.norm == 2:
            self.radius = torch.broadcast_to(value, leading).reshape(-1, 1)
        elif self.norm == math.inf:
            self.radius = torch.broadcast_to(value, (*leading, dimension)).reshape(-1, dimension)
        else:
            raise NotImplementedError('Split SDP supports only L2 balls and L-infinity boxes.')
        if not torch.isfinite(self.radius).all() or (self.radius < 0).any():
            raise ValueError('Root radii must be finite and nonnegative.')

    def support(self, coefficient):
        """Return the support function `max_{d in D} a^T d`: `r |a|_2` or `sum_i r_i |a_i|`.

        `coefficient` is `a`, `[rows, n_x]`; returns `[rows]`. The minimum of `a^T x`
        over the input set is `a^T center - support(a)`.
        """
        if self.norm == 2:
            return self.radius[:, 0] * coefficient.norm(dim=-1)
        return (self.radius * coefficient.abs()).sum(-1)

    def project(self, value):
        """Return the Euclidean projection of `value` `[rows, n_x]` onto `D`.

        Ball: a point outside is scaled back to norm `r`. Box: each coordinate is clipped to
        `[-r_i, r_i]`.
        """
        if self.norm == 2:
            # r / |value| capped at 1 keeps points inside; the floor 1e-30 avoids 0 / 0.
            return value * (
                self.radius / value.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            ).clamp_max(1)
        # Clipping is the projection in every norm sum_i w_i d_i^2 (w_i > 0) as well,
        # so it stays correct with per-coordinate step sizes.
        return value.clamp(-self.radius, self.radius)

    def support_point(self, coefficient):
        """Return a point of `D` that maximizes `a^T d`: `r a / |a|_2` or `r_i sign(a_i)`.

        `coefficient` is `a`, `[rows, n_x]`; the result has the same shape and is zero
        where `a` is zero.
        """
        if self.norm == 2:
            return (
                self.radius * coefficient / coefficient.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            )
        return self.radius * coefficient.sign()

    def units(self):
        """Return the typical size of a coordinate of a point of `D`, `[rows, n_x]`.

        Ball: `r / sqrt(n_x)`; box: `r_i`; at least 1e-4. The dual step of the input set is
        scaled by it for `preconditioner='support'`.
        """
        value = self.radius / math.sqrt(self.dimension) if self.norm == 2 else self.radius
        return value.clamp_min(1e-4).expand(-1, self.dimension)

    def metric_radius_squared(self, sigma):
        """Return `max_{d in D} sum_i d_i^2 / sigma_i` for dual step sizes `sigma > 0`.

        `sigma` is `[rows, n_x]`; returns `[rows]`. Ball: `r^2 / min_i sigma_i`; box:
        `sum_i r_i^2 / sigma_i`.
        """
        if self.norm == 2:
            # On the ball the maximum lies along the coordinate with the smallest sigma.
            return self.radius[:, 0].square() / sigma.amin(-1)
        return (self.radius.square() / sigma).sum(-1)


def outward_box_cast(lower, upper, dtype=torch.float32):
    """Return the interval `[lower, upper]` cast to `dtype`, never smaller.

    An endpoint that the cast rounds into the interval is moved one number of `dtype`
    outwards. Tensors that already have `dtype` are returned as they are.
    """
    if (lower > upper).any() or not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise ValueError('Input box endpoints must be finite and ordered.')
    if lower.dtype == dtype and upper.dtype == dtype:
        return lower, upper
    # Round to nearest, then step outwards where that lies inside; float64 compares
    # float32 and float64 values exactly.
    lo, hi = lower.to(dtype), upper.to(dtype)
    lo = torch.where(
        lo.double() > lower.double(), torch.nextafter(lo, torch.full_like(lo, -math.inf)), lo
    )
    hi = torch.where(
        hi.double() < upper.double(), torch.nextafter(hi, torch.full_like(hi, math.inf)), hi
    )
    return lo, hi
