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
"""Triton kernels for the per-neuron steps of split-PDHG and the quadratic bound intercepts.

Callers import this module only on CUDA, so Triton is not required on CPU. The comment above each
kernel gives its problem, argument layout and CPU counterpart. Every launch passes
enable_fp_fusion=False, because the kernels rely on rounded operations being carried out as
written.
"""

import torch
import triton
import triton.language as tl

# The CUDA math library (erf, expm1, nextafter, ...).
from triton.language.extra.cuda import libdevice as lib


# ----------------------------------------------------------------------
# Block update of the Gamma multipliers
#
# The F multipliers of a neuron (lower, then upper, without the range pair) are updated
# together in the metric H = rho I + U^T U (U [3, F], rho > 0, rescaled coordinates; built by
# optimize.split_pdhg.GammaBlockMetric), with g the ascent direction:
#
#     xnew  =  argmin over y >= 0 of   1/2 (y - x)^T H (y - x)  -  g^T (y - x).
#
# With w = U (xnew - x) in R^3, xnew(w) = max(x + (g - U^T w) / rho, 0), and w is the zero of
#
#     r(w)  =  rho (w + U x)  -  U max(rho x + g - U^T w, 0),
#
# the gradient of phi(w) = rho/2 |w + U x|^2 + 1/2 |max(rho x + g - U^T w, 0)|^2. Newton steps
# solve with rho I + U_A U_A^T (A: the coordinates where rho x + g - U^T w > 0), followed by a
# backtracking line search on phi. One program instance solves one neuron.
# ----------------------------------------------------------------------


# Solve the symmetric 3x3 system [[a, b, c], [b, d, e], [c, e, f]] (x0, x1, x2) = (r, s, t) by
# L D L^T without pivoting. The callers pass rho I + (a Gram matrix), rho > 0, so the pivots
# a, p and q are positive.
@triton.jit
def _solve(a, b, c, d, e, f, r, s, t):
    # Factorisation: L has the entries l10, l20, l21 below its unit
    # diagonal, and D = diag(a, p, q).
    l10 = b / a
    l20 = c / a
    p = d - l10 * b
    l21 = (e - l20 * b) / p
    q = f - l20 * c - l21 * l21 * p
    # Forward substitution with L, then division by D and back substitution
    # with L^T.
    y = s - l10 * r
    z = t - l20 * r - l21 * y
    x2 = z / q
    x1 = y / p - l21 * x2
    x0 = r / a - l10 * x1 - l20 * x2
    return x0, x1, x2


# The block update of one neuron in float32 (float64 on the CPU: split_pdhg.block_prox_cpu).
#
# Arguments (P program instances, one per neuron)
#     X, G     [P, F]      x and g
#     U        [P, 3, F]   the three rows of U, one after the other
#     D        [P]         rho
#     W        [P, 3]      in: the start value of w if WARM; out: the final w
#     O        [P, F]      out: xnew
#     Fail     [P]         out: bool, the stopping rule was not met in 40 steps or rho <= 0
#     Count    [P]         out: int32, the number of Newton steps
#     F, B                 multipliers of a neuron; B = F rounded up to a power of two, the
#                          lanes of an instance (lanes k >= F load zero and are not stored)
#     WARM                 start from W; else from w = (rho I + U U^T)^{-1} U g
#
# Differences from the float64 solve, numbered in the body:
# 1. If x_k >= 0, g_k = 0 where x_k > 0 and g_k <= 0 where x_k = 0, then xnew = x and w = 0
#    with no Newton step; else a warm w that must become zero never meets the stopping rule
#    (the residual and the tolerance both scale with w).
# 2. r(w) = rho w - U change with change = rho (xnew - x), without adding and subtracting rho U x.
# 3. Stop at |r(w)|_2 <= 16 eps (rho |w|_2 + |a|_2), eps = 2^-23, a_j = sum_k |U_jk| magnitude_k
#    with magnitude_k the size of the terms added to form change_k (the rounding error of r);
#    at most 40 Newton steps of at most 20 halvings, with the Armijo test
#    phi(w + s d) - phi(w) <= 1e-4 s r(w)^T d.
# 4. The line search forms phi(w + s d) - phi(w) per coordinate, without cancellation (`rem`).
@triton.jit
def _prox32(X, G, U, D, W, O, Fail, Count, F: tl.constexpr, B: tl.constexpr, WARM: tl.constexpr):
    # The data of neuron `pid`. u, v and z are the three rows of U.
    pid = tl.program_id(0)
    k = tl.arange(0, B)
    mask = k < F
    x = tl.load(X + pid * F + k, mask, 0)
    g = tl.load(G + pid * F + k, mask, 0)
    u = tl.load(U + pid * 3 * F + k, mask, 0)
    v = tl.load(U + pid * 3 * F + F + k, mask, 0)
    z = tl.load(U + pid * 3 * F + 2 * F + k, mask, 0)
    ridge = tl.load(D + pid)
    # The start value of w.
    if WARM:
        wx = tl.load(W + 3 * pid)
        wy = tl.load(W + 3 * pid + 1)
        wz = tl.load(W + 3 * pid + 2)
    else:
        gx = tl.sum(u * g, 0)
        gy = tl.sum(v * g, 0)
        gz = tl.sum(z * g, 0)
        wx, wy, wz = _solve(
            ridge + tl.sum(u * u, 0),
            tl.sum(u * v, 0),
            tl.sum(u * z, 0),
            ridge + tl.sum(v * v, 0),
            tl.sum(v * z, 0),
            ridge + tl.sum(z * z, 0),
            gx,
            gy,
            gz,
        )
    # Difference 1: is x already the solution? `stationary` is true if no
    # coordinate violates  x_k >= 0,  g_k = 0 where x_k > 0,  g_k <= 0 where
    # x_k = 0.  Then w = 0, and the loop below is skipped.
    stationary = (
        tl.sum(tl.where(mask & ((x < 0.0) | tl.where(x > 0.0, g != 0.0, g > 0.0)), 1, 0), 0) == 0
    )
    wx = tl.where(stationary, 0.0, wx)
    wy = tl.where(stationary, 0.0, wy)
    wz = tl.where(stationary, 0.0, wz)
    iteration = 0
    done = stationary
    while (iteration < 40) & (~done):
        # Difference 2: the residual r(w) = rho w - U change.
        shift = g - u * wx - v * wy - z * wz
        raw = ridge * x + shift
        active = (raw > 0) & mask
        change = tl.where(active, shift, -ridge * x)
        rx = ridge * wx - tl.sum(u * change, 0)
        ry = ridge * wy - tl.sum(v * change, 0)
        rz = ridge * wz - tl.sum(z * change, 0)
        # Difference 3: the tolerance. `forcing` bounds the size of the
        # terms of shift = g - U^T w before they cancel, and `source` is
        # rho |x|. A test relative to `change` alone would demand more
        # accuracy than float32 has once the outer iteration has nearly
        # converged and `change` is small.
        forcing = tl.abs(g) + tl.abs(u * wx) + tl.abs(v * wy) + tl.abs(z * wz)
        source = ridge * tl.abs(x)
        # A coordinate counts as inactive when the computed raw_k is not
        # positive. If raw_k is negative by less than its own rounding
        # error, the exact raw_k may be positive. That error is at most
        # gamma8 = 8 u / (1 - 8 u) times the terms raw_k was added from,
        # with the unit roundoff u = 2^-24. max(., 0) changes by no more
        # than its argument does, so the magnitude of such a coordinate
        # takes both terms.
        gamma8 = (8.0 * 5.9604644775390625e-8) / (1.0 - 8.0 * 5.9604644775390625e-8)
        raw_error = gamma8 * (source + forcing)
        uncertain_inactive = (~active) & mask & (raw >= -raw_error)
        magnitude = tl.where(
            active, forcing, tl.where(uncertain_inactive, source + forcing, source)
        )
        ax = tl.sum(tl.abs(u) * magnitude, 0)
        ay = tl.sum(tl.abs(v) * magnitude, 0)
        azsum = tl.sum(tl.abs(z) * magnitude, 0)
        scale = ridge * tl.sqrt(wx * wx + wy * wy + wz * wz) + tl.sqrt(
            ax * ax + ay * ay + azsum * azsum
        )
        # 16 eps with eps = 2^-23. The floor 1e-30 keeps tol positive.
        tol = 16.0 * 1.1920928955078125e-7 * tl.maximum(scale, 1.0e-30)
        err = tl.sqrt(rx * rx + ry * ry + rz * rz)
        done = err <= tol
        if ~done:
            # Newton direction d: (rho I + U_A U_A^T) d = -r(w).
            au = tl.where(active, u, 0.0)
            av = tl.where(active, v, 0.0)
            az = tl.where(active, z, 0.0)
            dx, dy, dz = _solve(
                ridge + tl.sum(au * u, 0),
                tl.sum(au * v, 0),
                tl.sum(au * z, 0),
                ridge + tl.sum(av * v, 0),
                tl.sum(av * z, 0),
                ridge + tl.sum(az * z, 0),
                -rx,
                -ry,
                -rz,
            )
            # Line search on phi. proj = U^T d, and directional = r(w)^T d.
            proj = u * dx + v * dy + z * dz
            directional = rx * dx + ry * dy + rz * dz
            step = 1.0
            inner = 0
            accepted = False
            while (inner < 20) & (~accepted):
                displacement = step * proj
                trial = raw - displacement
                # Difference 4. With p(s) = 1/2 max(s, 0)^2, `rem` is
                #     p(trial) - p(raw) + max(raw, 0) displacement,
                # the part of phi(w + step d) - phi(w) that is neither
                # linear nor quadratic in the step. It is written case by
                # case, so that no two large squares are subtracted:
                #     raw > 0, trial >= 0      1/2 displacement^2
                #     raw > 0, trial <  0      raw (displacement - raw / 2)
                #     raw <= 0                 1/2 max(trial, 0)^2
                positive = tl.maximum(trial, 0.0)
                rem = tl.where(
                    raw > 0,
                    tl.where(
                        trial >= 0,
                        0.5 * displacement * displacement,
                        raw * (displacement - 0.5 * raw),
                    ),
                    0.5 * positive * positive,
                )
                diff = (
                    step * directional
                    + 0.5 * ridge * step * step * (dx * dx + dy * dy + dz * dz)
                    + tl.sum(rem, 0)
                )
                accepted = diff <= 1.0e-4 * step * directional
                step = tl.where(accepted, step, step * 0.5)
                inner += 1
            wx += step * dx
            wy += step * dy
            wz += step * dz
        iteration += 1
    shift = g - u * wx - v * wy - z * wz
    raw = ridge * x + shift
    active = (raw > 0) & mask
    # `done` is the result of the last stopping test inside the loop. That
    # test is made at the returned w unless the loop ran into the cap of 40
    # steps, whose last step moves w after the test: then `failure` is
    # reported conservatively (the float64 block_prox_cpu tests the final w
    # again instead). The residual is not computed a second time: a second
    # float32 evaluation could round differently and contradict the test.
    failure = (~done) | (~(ridge > 0.0))
    # xnew = max(x + shift / rho, 0) on the active coordinates, zero on the
    # others.
    out = tl.where(active, tl.maximum(x + shift / ridge, 0.0), 0.0)
    tl.store(O + pid * F + k, out, mask)
    tl.store(Fail + pid, failure)
    tl.store(Count + pid, iteration)
    tl.store(W + 3 * pid, wx)
    tl.store(W + 3 * pid + 1, wy)
    tl.store(W + 3 * pid + 2, wz)


def block_prox_fp32(x, g, u, ridge, w=None):
    """Block update of the Gamma multipliers on the GPU, in float32.

    Per neuron, `xnew = argmin_{y >= 0} 1/2 (y - x)^T (rho I + U^T U) (y - x) - g^T (y - x)`;
    `x` and `g` are [..., F], `u` [..., 3, F] and `ridge` (rho) [..., 1], all float32.
    `w` [..., 3], if given, is the `U (xnew - x)` of an earlier call: the start, overwritten in
    place with the final w (it must be contiguous). Returns `(xnew, fail, count)`: `fail`
    [...] where 40 Newton steps did not meet the stopping rule or rho <= 0, `count` [...] the
    Newton steps. CPU counterpart, in float64: `split_pdhg.block_prox_cpu`.
    """
    if any(t.dtype != torch.float32 for t in (x, g, u, ridge)):
        raise TypeError('FP32 block prox requires FP32 inputs and metric.')
    x = x.contiguous()
    g = g.contiguous()
    u = u.contiguous()
    ridge = ridge.contiguous()
    warm = w is not None
    if w is None:
        w = torch.empty((*x.shape[:-1], 3), device=x.device, dtype=x.dtype)
    out = torch.empty_like(x)
    fail = torch.empty(x.shape[:-1], device=x.device, dtype=torch.bool)
    count = torch.empty_like(fail, dtype=torch.int32)
    # enable_fp_fusion=False: no fused multiply-add. The residual and the line-search
    # difference avoid cancellation only if the operations are carried out as written.
    f = x.shape[-1]
    _prox32[(x.numel() // f,)](
        x,
        g,
        u,
        ridge,
        w,
        out,
        fail,
        count,
        f,
        triton.next_power_of_2(f),
        warm,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out, fail, count


# ----------------------------------------------------------------------
# Proximal step of the sector multipliers
#
# The term of a sector is (|e| + delta |o|)^2 / (2 lam), delta = |A_upper - A_lower| / 2
# (lam, o: Lambda, Omega; theorem.general.sector_terms). From (lam0, e0, o0) with the step
# sizes (t_lam, t_e, t_o), each (row, neuron, sector) solves
#
#     minimise over lam >= 0, e, o   (|e| + delta |o|)^2 / (2 lam)  +  (lam - lam0)^2 / (2 t_lam)
#                                    +  (e - e0)^2 / (2 t_e)  +  (o - o0)^2 / (2 t_o).
#
# With a = |e0|, b = |o0| and q(lam) the largest of the candidates of the cases
#
#     (a + delta b) / (lam + t_e + delta^2 t_o)      e != 0 and o != 0
#     a / (lam + t_e)                                o = 0
#     delta b / (lam + delta^2 t_o)                  e = 0
#
# the minimiser is e = sign(e0) max(a - t_e q, 0), o = sign(o0) max(b - t_o delta q, 0), and lam
# is the zero of the increasing d(lam) = (lam - lam0) / t_lam - q(lam)^2 / 2. The zero lies in
# [low, low + mass^(1/3)], low = max(lam0, 0), mass = t_lam (a + delta b)^2 / 2, since
# q <= (a + delta b) / lam (a bracket from q(0) would overflow for delta near zero).
# ----------------------------------------------------------------------


# Every (row, neuron, sector) on its own: 32 Newton steps on d from the top of the bracket;
# each moves one end of the bracket, and a point outside it is replaced by the midpoint.
# CPU counterpart: optimize.split_pdhg.sector_prox with weight 1.
#
# Arguments: ten flat arrays of SIZE elements
#     L, U, O, D     lam0, e0, o0 and delta (its absolute value is used)
#     TL, TU, TO     the step sizes t_lam, t_e and t_o
#     RL, RU, RO     out: lam, e and o
#     SIZE, BS       the number of elements, and elements per program instance (its lanes)
#
# The apex: if -lam0 / t_lam >= q(0)^2 / 2 with q(0) = max(a / t_e, b / (delta t_o)), then
# d(lam) >= 0 for all lam > 0 and the result is lam = e = o = 0 (where delta = 0, the second
# entry of q(0) is left out and o keeps o0).
@triton.jit
def _featurewise_kernel(L, U, O, D, TL, TU, TO, RL, RU, RO, SIZE: tl.constexpr, BS: tl.constexpr):
    # The elements of this instance.
    ix = tl.program_id(0) * BS + tl.arange(0, BS)
    ok = ix < SIZE
    l0 = tl.load(L + ix, ok, 0.0)
    u = tl.load(U + ix, ok, 0.0)
    o = tl.load(O + ix, ok, 0.0)
    d = tl.abs(tl.load(D + ix, ok, 0.0))
    tlam = tl.load(TL + ix, ok, 1.0)
    tu = tl.load(TU + ix, ok, 1.0)
    to = tl.load(TO + ix, ok, 1.0)
    tiny = 1e-30 if U.dtype.element_ty == tl.float32 else 1e-300
    a = tl.abs(u)
    b = tl.abs(o)
    # The bracket [low, high] of the zero of d, and the apex test.
    low = tl.maximum(l0, 0.0)
    mass = 0.5 * tlam * (a + d * b) * (a + d * b)
    high = low + tl.exp(tl.log(tl.maximum(mass, tiny)) / 3.0)
    qzero = tl.maximum(a / tu, tl.where(d > 0, b / tl.maximum(d * to, tiny), 0.0))
    apex = -l0 / tlam >= 0.5 * qzero * qzero
    lam = high
    # Newton iteration on d(lam) inside the bracket.
    for _ in range(32):
        den0 = lam + tu + d * d * to
        den1 = lam + tu
        den2 = tl.maximum(lam + d * d * to, tiny)
        q0 = (a + d * b) / den0
        q1 = a / den1
        q2 = d * b / den2
        q = tl.maximum(q0, tl.maximum(q1, q2))
        den = tl.where(q0 >= tl.maximum(q1, q2), den0, tl.where(q1 >= q2, den1, den2))
        derivative = (lam - l0) / tlam - 0.5 * q * q
        low = tl.where(derivative < 0, lam, low)
        high = tl.where(derivative < 0, high, lam)
        proposal = lam - derivative / (1.0 / tlam + q * q / den)
        lam = tl.where((proposal >= low) & (proposal <= high), proposal, 0.5 * (low + high))
    # At the apex lam = 0; e and o are set to zero further below. Otherwise
    # q at the final lam, and the shrinkage of e0 and o0.
    lam = tl.where(apex, 0.0, lam)
    q = tl.maximum(
        (a + d * b) / (lam + tu + d * d * to),
        tl.maximum(a / (lam + tu), d * b / tl.maximum(lam + d * d * to, tiny)),
    )
    un = tl.where(u >= 0, 1.0, -1.0) * tl.maximum(a - tu * q, 0.0)
    on = tl.where(o >= 0, 1.0, -1.0) * tl.maximum(b - to * d * q, 0.0)
    un = tl.where(apex, 0.0, un)
    on = tl.where(apex & (d > 0), 0.0, on)
    tl.store(RL + ix, lam, ok)
    tl.store(RU + ix, un, ok)
    tl.store(RO + ix, on, ok)


@torch.no_grad()
def featurewise_sector_prox(lam, u, o, delta, tlam, tu, to):
    """Proximal step of the sector multipliers on the GPU, one lambda per (row, neuron, sector).

    `lam`, `u`, `o` are lam0, e0, o0 and `tlam`, `tu`, `to` their step sizes, all
    broadcast to the shape of `u`; the problem is stated above `_featurewise_kernel`. Returns
    `(lam, e, o)`, with exact zeros where the minimiser is `lam = 0` (`o` only where
    `delta > 0`). CPU counterpart: `split_pdhg.sector_prox` with weight 1.
    """
    lam, u, o, delta, tlam, tu, to = [
        v.expand_as(u).contiguous() for v in (lam, u, o, delta, tlam, tu, to)
    ]
    rl = torch.empty_like(lam)
    ru = torch.empty_like(u)
    ro = torch.empty_like(o)
    # 256 elements per program instance.
    _featurewise_kernel[(triton.cdiv(u.numel(), 256),)](
        lam,
        u,
        o,
        delta,
        tlam,
        tu,
        to,
        rl,
        ru,
        ro,
        u.numel(),
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return rl, ru, ro


# ----------------------------------------------------------------------
# Intercepts of anchored quadratic bounds, float32
#
# For a curvature D and slope P chosen first, the best intercept Q of the lower bound
# 1/2 D t^2 + P t + Q <= f(c + t) on an interval is the minimum of the residual
#
#     res(t)  =  sign f(c + t)  -  1/2 D t^2  -  P t,        lower - c <= t <= upper - c,
#
# with sign = +1 (an upper bound: sign = -1 and the negated D and P), f tanh, sigmoid, sin or
# GELU, and in the anchored ("delta") form f(c + t) - f(c) in place of f(c + t). The intercept
# must hold at every t, so the result is a lower bound of the minimum that covers the points
# between evaluations and the float32 rounding. Branch and bound with 16 cells (on the CPU:
# constraints.quadratic_bounds.minimum_centered):
#
# * `_value` encloses res at a point in [value - guard, value + guard].
# * `_cell` bounds res on a cell of width h: min >= min(res(left), res(right)) - M h^2 / 8,
#   M >= max |res''|.
# * `_anchored_minimum_kernel` halves the 16 cells in each iteration, keeps the 16 halves with
#   the smallest lower bounds and records the smallest bound among the dropped ones (the
#   "ledger"). Every point lies in a kept cell or one in the ledger, so the minimum of the
#   ledger and the kept bounds is a lower bound after any number of iterations.
# ----------------------------------------------------------------------


# `_up` and `_down`: the next float32 above and below x, to round a
# bound in its safe direction.
@triton.jit
def _up(x):
    return lib.nextafter(x, tl.full((), float('inf'), tl.float32))


@triton.jit
def _down(x):
    return lib.nextafter(x, tl.full((), -float('inf'), tl.float32))


# gelu(c + t) - gelu(c) = t Phi(c + t) + c (Phi(c + t) - Phi(c)) in float32 with an error bound
# (CPU: constraints.quadratic_bounds._gelu_delta). Phi(c + t) - Phi(c) comes from the form with the
# smaller error bound:
#
#     direct     1/2 (a - b), from erfc of the same tail when c and c + t have the same sign
#                (no two numbers near 1 are subtracted), from erf otherwise
#     integral   Simpson's rule with 8 subintervals for the normal density phi over [c, c + t];
#                the error adds the remainder |t|^5 / (180 * 8^4) max |phi''''|,
#                phi'''' = (x^4 - 6 x^2 + 3) phi
#
# Returns (value, error), the error rounded up. `unit` is the unit roundoff 2^-24 and `tiny`
# the smallest normal float32; the multiples of `unit` cover the rounded operations.
@triton.jit
def _gelu_delta(t, c):
    unit: tl.constexpr = 5.960464477539063e-8
    tiny: tl.constexpr = 1.1754943508222875e-38
    inv2: tl.constexpr = 0.7071067811865476
    invpi: tl.constexpr = 0.3989422804014327
    x = c + t
    phi_x = lib.exp(-0.5 * x * x) * invpi
    cdf_x = 0.5 * lib.erfc(-x * inv2)
    # The direct difference 1/2 (a - b) = Phi(x) - Phi(c), and its error.
    positive = (x >= 0) & (c >= 0)
    negative = (x <= 0) & (c <= 0)
    a = tl.where(
        positive, lib.erfc(c * inv2), tl.where(negative, lib.erfc(-x * inv2), lib.erf(x * inv2))
    )
    b = tl.where(
        positive, lib.erfc(x * inv2), tl.where(negative, lib.erfc(-c * inv2), lib.erf(c * inv2))
    )
    direct = 0.5 * (a - b)
    direct_error = (32 * unit) * (tl.abs(a) + tl.abs(b)) + (8 * unit) * (tl.abs(c) + tl.abs(x)) * (
        lib.exp(-0.5 * c * c) + lib.exp(-0.5 * x * x)
    ) * invpi
    # Simpson's rule on nine nodes: weights 1 4 2 4 2 4 2 4 1, times t / 24.
    integral = tl.full(t.shape, 0.0, tl.float32)
    sum_abs = tl.full(t.shape, 0.0, tl.float32)
    for i in tl.static_range(9):
        node = c + t * (i / 8.0)
        phi = lib.exp(-0.5 * node * node) * invpi
        weight = 1 if i == 0 or i == 8 else (4 if i % 2 else 2)
        integral = integral + weight * phi
        error = (32 * unit) * phi * (1 + node * node + tl.abs(node) * (tl.abs(c) + tl.abs(t)))
        sum_abs = sum_abs + weight * error
    integral = integral * t / 24.0
    integral_error = sum_abs * tl.abs(t) / 24.0 + (16 * unit) * tl.abs(integral)
    # A bound on |phi''''| over the interval, from the smallest and the
    # largest |x| on it, and never more than 3.
    minimum = tl.where(
        ((c <= 0) & (x >= 0)) | ((x <= 0) & (c >= 0)), 0.0, tl.minimum(tl.abs(c), tl.abs(x))
    )
    maximum = tl.maximum(tl.abs(c), tl.abs(x))
    fourth = tl.minimum(
        3.0,
        (maximum * maximum * maximum * maximum + 6 * maximum * maximum + 3)
        * lib.exp(-0.5 * minimum * minimum)
        * invpi,
    )
    abs_t = tl.abs(t)
    integral_error = integral_error + fourth * (abs_t * abs_t * abs_t * abs_t * abs_t) / (
        180.0 * 4096.0
    ) * (1 + 64 * unit)
    # The better of the two differences, then the value and its error.
    choose = integral_error < direct_error
    diff = tl.where(choose, integral, direct)
    de = tl.where(choose, integral_error, direct_error)
    value = t * cdf_x + c * diff
    error = tl.abs(c) * de + (64 * unit) * (tl.abs(t) * tl.abs(cdf_x) + tl.abs(c) * tl.abs(diff))
    argerr = (2 * unit) * (tl.abs(c) + tl.abs(t))
    error = error + argerr * (tl.abs(x) + argerr) * phi_x * (1 + 64 * unit)
    error = error + (8 * unit) * tl.abs(t) * tl.abs(x) * phi_x + 16 * tiny
    return value, _up(error)


# The residual res(t) = sign f(c + t) - 1/2 D t^2 - P t at one point, enclosed (CPU:
# constraints.quadratic_bounds._value). KIND: 0 tanh, 1 sigmoid, 2 sin, 3 GELU; RELATIVE uses
# f(c + t) - f(c) in place of f(c + t). Returns (value - guard rounded down, value + guard
# rounded up, guard). The guard is multiples of `unit` (2^-24) of the terms, plus
# `argument_error` (the rounding of x = c + t) times a bound on |f'| near x, plus 16 `tiny`.
#
# With RELATIVE, f(c + t) - f(c) comes from formulas that do not cancel:
#   sin       2 sin(t / 2) cos(c + t / 2)
#   tanh      c and x on the same side of zero:
#                 sign(t) 2 exp(-2 min(|c|, |x|)) (1 - exp(-2 |t|))
#                 / ((1 + exp(-2 |c|)) (1 + exp(-2 |x|)))
#             otherwise tanh(x) - tanh(c), a sum of two numbers of the same sign
#   sigmoid   1/2 (tanh(x / 2) - tanh(c / 2)), with the formulas of tanh
#   GELU      `_gelu_delta`
@triton.jit
def _value(t, c, D, P, sign, KIND: tl.constexpr, RELATIVE: tl.constexpr):
    unit: tl.constexpr = 5.960464477539063e-8
    tiny: tl.constexpr = 1.1754943508222875e-38
    x = c + t
    quadratic = 0.5 * D * (t * t)
    linear = P * t
    argument_error = (2 * unit) * (tl.abs(c) + tl.abs(t)) + tiny
    minabs = tl.maximum(tl.abs(x) - argument_error, 0.0)
    # f(x), and a bound on |f'| within argument_error of x: sech^2 for tanh
    # and sigmoid' for sigmoid, both at the smallest possible |x|; 1 for
    # sin; 2 for GELU.
    if KIND == 0:
        f = lib.tanh(x)
        e = lib.exp(-2 * minabs)
        derivative = 4 * e / ((1 + e) * (1 + e))
    elif KIND == 1:
        f = 1.0 / (1.0 + lib.exp(-x))
        e = lib.exp(-minabs)
        derivative = e / ((1 + e) * (1 + e))
    elif KIND == 2:
        f = lib.sin(x)
        derivative = tl.full(t.shape, 1.0, tl.float32)
    else:
        f = x * 0.5 * lib.erfc(-x * 0.7071067811865476)
        derivative = tl.full(t.shape, 2.0, tl.float32)
    derivative = _up(derivative * (1 + 16 * unit))
    # The anchored forms of f with their guards; the last branch is the
    # guard of the plain form.
    if RELATIVE and KIND == 3:
        f, ferror = _gelu_delta(t, c)
        guard = ferror + (16 * unit) * (tl.abs(f) + tl.abs(quadratic) + tl.abs(linear)) + 16 * tiny
    elif RELATIVE and KIND == 2:
        sine = lib.sin(t * 0.5)
        cosine = lib.cos(c + t * 0.5)
        f = 2 * sine * cosine
        guard = (
            (64 * unit) * tl.abs(f)
            + 2 * tl.abs(sine) * argument_error
            + (16 * unit) * (tl.abs(quadratic) + tl.abs(linear))
            + 16 * tiny
        )
    elif RELATIVE:
        # tanh as it is; sigmoid through tanh of half the arguments.
        if KIND == 0:
            cc = c
            tt = t
            scale = 1.0
        else:
            cc = c * 0.5
            tt = t * 0.5
            scale = 0.5
        xx = cc + tt
        same = ((cc >= 0) & (xx >= 0)) | ((cc <= 0) & (xx <= 0))
        ec = lib.exp(-2 * tl.abs(cc))
        ex = lib.exp(-2 * tl.abs(xx))
        t_sign = tl.where(tt > 0, 1.0, tl.where(tt < 0, -1.0, 0.0))
        same_value = (
            t_sign
            * 2
            * lib.exp(-2 * tl.minimum(tl.abs(cc), tl.abs(xx)))
            * (-lib.expm1(-2 * tl.abs(tt)))
            / ((1 + ec) * (1 + ex))
        )
        crossing_value = lib.tanh(xx) - lib.tanh(cc)
        f = scale * tl.where(same, same_value, crossing_value)
        # The effect of the rounded argument. Away from zero the same-side
        # formula changes at most by the factor exp(factor * argument_error)
        # (`factor` bounds the logarithmic derivative of the formula in
        # x). Otherwise the absolute bound argument_error * |f'| is used.
        stable_same = same & (tl.abs(xx) > argument_error)
        factor: tl.constexpr = 4 if KIND == 0 else 2
        argument_guard = tl.where(
            stable_same, tl.abs(f) * lib.expm1(factor * argument_error), argument_error * derivative
        )
        guard = (
            (64 * unit) * tl.abs(f)
            + (16 * unit) * (tl.abs(quadratic) + tl.abs(linear))
            + argument_guard
            + 16 * tiny
        )
    else:
        guard = (
            (16 * unit) * (tl.abs(f) + tl.abs(quadratic) + tl.abs(linear))
            + argument_error * derivative
            + 16 * tiny
        )
    value = sign * f - quadratic - linear
    guard = _up(guard)
    return _down(value - guard), _up(value + guard), guard


# Lower bound of the residual on one cell [left, right] (CPU: constraints.quadratic_bounds._cell):
#
#     min over the cell  >=  min(res(left), res(right))  -  M h^2 / 8,       h = right - left,
#
# with M = |D| plus a bound on |f''| on the cell (minabs, maxabs: the smallest and largest |x|
# there, widened by the rounding of x = c + t; the bounds of tanh and sigmoid are capped by
# their maxima 4 / (3 sqrt 3) and 1 / (6 sqrt 3)):
#
#     tanh      |f''| = 2 sech^2 |tanh|    <=  8 e / (1 + e)^2 tanh(maxabs),      e = exp(-2 minabs)
#     sigmoid   |f''| = f' |tanh(x / 2)|   <=  e / (1 + e)^2 tanh(maxabs / 2),    e = exp(-minabs)
#     sin       1
#     GELU      sqrt(2 / pi)
#
# Returns the lower bound rounded down, the smaller upper end of the enclosures at left and
# right (an upper bound of the minimum on the cell), and the larger of the two guards.
@triton.jit
def _cell(left, right, c, D, P, sign, KIND: tl.constexpr, RELATIVE: tl.constexpr):
    unit: tl.constexpr = 5.960464477539063e-8
    # The enclosures at the two ends, and the range of x on the cell.
    lo1, hi1, g1 = _value(left, c, D, P, sign, KIND, RELATIVE)
    lo2, hi2, g2 = _value(right, c, D, P, sign, KIND, RELATIVE)
    xlo = c + left
    xhi = c + right
    err = 2 * unit * (tl.abs(c) + tl.maximum(tl.abs(left), tl.abs(right)))
    xlo = xlo - err
    xhi = xhi + err
    minabs = tl.where((xlo <= 0) & (xhi >= 0), 0.0, tl.minimum(tl.abs(xlo), tl.abs(xhi)))
    maxabs = tl.maximum(tl.abs(xlo), tl.abs(xhi))
    if KIND == 0:
        e = lib.exp(-2 * minabs)
        curvature = tl.minimum(8 * e / ((1 + e) * (1 + e)) * lib.tanh(maxabs), 0.769800358919501)
    elif KIND == 1:
        e = lib.exp(-minabs)
        curvature = tl.minimum(
            e / ((1 + e) * (1 + e)) * lib.tanh(maxabs * 0.5), 0.09622504486493763
        )
    elif KIND == 2:
        curvature = tl.full(left.shape, 1.0, tl.float32)
    else:
        curvature = tl.full(left.shape, 0.7978845608028654, tl.float32)
    # M, h and the remainder M h^2 / 8, each rounded up.
    M = _up(tl.abs(D) + curvature * (1 + 32 * unit))
    h = _up(right - left)
    remainder = _up(M * (h * h) * 0.125 * (1 + 8 * unit))
    return _down(tl.minimum(lo1, lo2) - remainder), tl.minimum(hi1, hi2), tl.maximum(g1, g2)


# The enclosure of the minimum for one element (CPU: constraints.quadratic_bounds.minimum_centered).
#
# Arguments: flat float32 arrays, one element per program instance
#     L, H         the interval [lower, upper] of x = c + t
#     C, D, P, S   c, and the curvature, slope and sign of the residual
#     OUT          out: the lower bound of the minimum of the residual
#     UPPER        out: an upper bound of the minimum, from the evaluated points
#     DISCARD      out: the ledger, the smallest lower bound among the dropped cells
#     GUARD        out: the largest guard of the evaluations in the iterations
#     ITERATIONS   the number of refinements (the only stopping rule)
#     KIND, RELATIVE   as in `_value`
#
# 32 lanes; lanes 0..15 hold the 16 cells. An iteration bounds their 32 halves (lanes k and
# k + 16 are the halves of cell k) and sorts the lanes by lower bound, so that the 16 cells to
# keep are in lanes 0..15 again.
@triton.jit
def _anchored_minimum_kernel(
    L,
    H,
    C,
    D,
    P,
    S,
    OUT,
    UPPER,
    DISCARD,
    GUARD,
    ITERATIONS: tl.constexpr,
    KIND: tl.constexpr,
    RELATIVE: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, 32)
    lower = tl.load(L + pid)
    upper = tl.load(H + pid)
    c = tl.load(C + pid)
    dd = tl.load(D + pid)
    pp = tl.load(P + pid)
    sign = tl.load(S + pid)
    # The interval of t = x - c, rounded outwards, and its 16 equal cells.
    # The two outer ends are set to the ends of the interval exactly.
    left0 = _down(lower - c)
    right0 = _up(upper - c)
    left = left0 + (right0 - left0) * (lane / 16.0)
    right = left0 + (right0 - left0) * ((lane + 1) / 16.0)
    left = tl.where(lane == 0, left0, left)
    right = tl.where(lane == 15, right0, right)
    ledger = tl.full((), float('inf'), tl.float32)
    upper_bound = tl.full((), float('inf'), tl.float32)
    max_guard = tl.full((), 0.0, tl.float32)
    for _ in range(ITERATIONS):
        # Halve the 16 cells: lanes 0..15 take the left halves and lanes
        # 16..31 the right halves. Then bound all 32.
        a = tl.gather(left, lane % 16, 0)
        b = tl.gather(right, lane % 16, 0)
        middle = a * 0.5 + b * 0.5
        l = tl.where(lane < 16, a, middle)
        r = tl.where(lane < 16, middle, b)
        lb, ub, guard = _cell(l, r, c, dd, pp, sign, KIND, RELATIVE)
        upper_bound = tl.minimum(upper_bound, tl.min(ub, 0))
        max_guard = tl.maximum(max_guard, tl.max(guard, 0))
        # Sort the lanes by lb. Only keys can be sorted, so the lane number
        # is packed into the key: the bits of the float32 lb, remapped so
        # that they are ordered as unsigned integers in the way the floats
        # are (negative numbers have their bits inverted, the others get
        # the top bit set), shifted left by 5 bits, plus the lane number in
        # the low 5 bits. The key is a 64-bit integer; no float64 arithmetic
        # is involved.
        bits = lb.to(tl.uint32, bitcast=True)
        ordered_bits = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
        key = (ordered_bits.to(tl.uint64) << 5) | lane.to(tl.uint64)
        sorted_key = tl.sort(key, descending=False)
        index = (sorted_key & 31).to(tl.int32)
        sorted_lb = tl.gather(lb, index, 0)
        # After sorting, lanes 16..31 are the dropped halves; the smallest
        # of their lower bounds goes into the ledger. Lanes 0..15 are kept.
        ledger = tl.minimum(ledger, tl.min(tl.where(lane >= 16, sorted_lb, float('inf')), 0))
        left = tl.gather(l, index, 0)
        right = tl.gather(r, index, 0)
    # The bounds of the 16 cells that remain (lanes 0..15).
    lb, ub, guard = _cell(left, right, c, dd, pp, sign, KIND, RELATIVE)
    lower_bound = tl.minimum(ledger, tl.min(tl.where(lane < 16, lb, float('inf')), 0))
    upper_bound = tl.minimum(upper_bound, tl.min(tl.where(lane < 16, ub, float('inf')), 0))
    tl.store(OUT + pid, lower_bound)
    tl.store(UPPER + pid, upper_bound)
    tl.store(DISCARD + pid, ledger)
    tl.store(GUARD + pid, max_guard)


@torch.no_grad()
def minimum_centered_cuda(
    lower, upper, center, D, P, sign=1.0, activation='tanh', *, slots=16, iterations=18
):
    """Lower bound of the minimum of a residual on an interval, on the GPU in float32.

    Per element, encloses

        min over x in [lower, upper] of   sign f(x) - D (x - c)^2 / 2 - P (x - c)

    (`f(x) - f(c)` for an `activation` ending in `'_delta'`), the best intercept of a
    quadratic bound, by the branch and bound of `constraints.quadratic_bounds.minimum_centered`
    with 16 cells. `iterations` (at least 1) halvings tighten the result; it is valid after any
    number. Returns a `constraints.quadratic_bounds.MinimumEnclosure` of the broadcast shape.
    """
    from .constraints.quadratic_bounds import MinimumEnclosure

    if slots != 16:
        raise NotImplementedError(
            'The fused oracle currently implements the reference 16-slot policy.'
        )
    values = torch.broadcast_tensors(
        *[
            torch.as_tensor(v, dtype=torch.float32, device=lower.device)
            for v in (lower, upper, center, D, P, sign)
        ]
    )
    if not lower.is_cuda:
        raise ValueError('The fused scalar oracle requires CUDA.')
    if not all(torch.isfinite(v).all() for v in values) or (values[0] > values[1]).any():
        raise ValueError('Finite ordered bounds and coefficients are required.')
    if iterations < 1:
        raise ValueError('At least one continuous refinement is required.')
    # Six flat arrays in, four out; one program instance per element.
    shape = values[0].shape
    args = [v.contiguous().flatten() for v in values]
    outputs = [torch.empty_like(args[0]) for _ in range(4)]
    kinds = {'tanh': 0, 'sigmoid': 1, 'sin': 2, 'gelu': 3}
    kind = kinds[activation.removesuffix('_delta')]
    _anchored_minimum_kernel[(args[0].numel(),)](
        *args,
        *outputs,
        iterations,
        kind,
        activation.endswith('_delta'),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return MinimumEnclosure(*(v.reshape(shape) for v in outputs), iterations)
