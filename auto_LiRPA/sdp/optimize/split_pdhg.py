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
"""Split-PDHG optimizer: PDHG iterations on the multipliers of an SDP-CROWN problem.

The bound at multipliers x is constant + <linear, x> - P(x) - S(K x - k), where P is the sector
penalty with the sign constraints and S is a sum of support functions. It is solved as the saddle
point max_x min_{y in Y} <linear, x> - P(x) - <y, K x - k> (`SplitBoundProblem`). Any x with
nonnegative multipliers gives a valid bound; the reported bound is the library's backward pass
over the multipliers stored on the nodes.
"""

import math
import time
from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from ..domain.input_set import RootSupport
from .rows import GramRows, layer_rows
from ..problem import LayerDomain, LayerMultipliers, cast_problem


# ----------------------------------------------------------------------
# Proximal step of the sector multipliers (CPU)
# ----------------------------------------------------------------------
@torch.no_grad()
def sector_prox(lam0, e0, Omega0, delta, tl, te, to, weight, iterations=32):
    """Compute the proximal step of the sector penalty for one lambda and the pairs sharing it.

    The step solves

        min over lambda >= 0, e, Omega of
            sum_i w_i (|e_i| + delta_i |Omega_i|)^2 / (2 lambda) + (lambda - lam0)^2 / (2 tl)
            + sum_i (e_i - e0_i)^2 / (2 te_i) + (Omega_i - Omega0_i)^2 / (2 to_i).

    For a fixed lambda each pair (e_i, Omega_i) shrinks in closed form, and lambda solves a
    monotone scalar equation by Newton steps safeguarded by bisection.

    Args:
        lam0: Starting lambda, [..., 1 or n, s]; the pairs it broadcasts over share one lambda.
        e0, Omega0: Starting pairs, [..., n, s].
        delta: Sector half widths, [..., n, s].
        tl, te, to: Step sizes of lambda, e and Omega.
        weight: Pair weights w, [..., n, s]; pairs with weight 0 are returned unchanged.
        iterations: Number of safeguarded Newton steps.

    Returns:
        (lambda, e, Omega) with the shapes of (lam0, e0, Omega0).
    """
    a, b = e0.abs(), Omega0.abs()
    w = weight.clamp_min(0)
    safe_w = torch.where(w > 0, w, torch.ones_like(w))
    tiny = torch.finfo(e0.dtype).tiny

    def reduce(value):
        return value.sum_to_size(lam0.shape)

    # Bracket of the root: [max(lam0, 0), that + (cube root of the mass)].
    low = lam0.clamp_min(0)
    mass = 0.5 * tl * reduce(w * (a + delta * b).square())
    high = low + mass.clamp_min(0).pow(1.0 / 3.0)
    q_at_zero = torch.maximum(
        w * a / (w * te).clamp_min(tiny), w * delta * b / (w * delta.square() * to).clamp_min(tiny)
    )
    # lambda = 0 is optimal when the equation already holds with ">=" there.
    apex = -lam0 / tl >= 0.5 * reduce(q_at_zero.square() / safe_w)
    lam = high
    for _ in range(iterations):
        den0 = (lam + w * (te + delta.square() * to)).clamp_min(tiny)
        den1 = (lam + w * te).clamp_min(tiny)
        den2 = (lam + w * delta.square() * to).clamp_min(tiny)
        q0, q1, q2 = w * (a + delta * b) / den0, w * a / den1, w * delta * b / den2
        q = torch.maximum(q0, torch.maximum(q1, q2))
        den = torch.where(q0 >= torch.maximum(q1, q2), den0, torch.where(q1 >= q2, den1, den2))
        derivative = (lam - lam0) / tl - 0.5 * reduce(q.square() / safe_w)
        low = torch.where(derivative < 0, lam, low)
        high = torch.where(derivative < 0, high, lam)
        second = 1 / tl + reduce(q.square() / (safe_w * den))
        proposal = lam - derivative / second
        lam = torch.where((proposal >= low) & (proposal <= high), proposal, 0.5 * (low + high))
    lam = torch.where(apex, torch.zeros_like(lam), lam)
    # Shrink e and Omega with the final lambda; lambda = 0 forces them to zero.
    q = torch.maximum(
        w * (a + delta * b) / (lam + w * (te + delta.square() * to)).clamp_min(tiny),
        torch.maximum(
            w * a / (lam + w * te).clamp_min(tiny),
            w * delta * b / (lam + w * delta.square() * to).clamp_min(tiny),
        ),
    )
    e = e0.sign() * (a - te * q).clamp_min(0)
    Omega = Omega0.sign() * (b - to * delta * q).clamp_min(0)
    e = torch.where((lam == 0) & (w > 0), torch.zeros_like(e), e)
    Omega = torch.where((lam == 0) & (w > 0) & (delta > 0), torch.zeros_like(Omega), Omega)
    return lam, e, Omega


# ----------------------------------------------------------------------
# Block update of the Gamma multipliers
# ----------------------------------------------------------------------
def block_prox_cpu(x, gradient, U, ridge, max_iterations=40):
    """Compute the joint step of the gamma multipliers of each neuron in float64 (CPU path).

    Per neuron, `max_{x >= 0} <gradient, x> - ridge / 2 |x - x_old|^2 - 1/2 |U (x - x_old)|^2`
    is solved by `x = max(x_old + (gradient - U^T w) / ridge, 0)`, with the three numbers
    `w = U (x - x_old)` found by semismooth Newton with a line search.

    Args:
        x: Current multipliers x_old, [..., 2 (q - 1)].
        gradient: Ascent direction, [..., 2 (q - 1)].
        U: Rows of the metric, [..., 3, 2 (q - 1)].
        ridge: Ridge of the metric, [..., 1].
        max_iterations: Maximum number of Newton steps.

    Returns:
        The new x, and `failed` [...], True where the residual of the equation for w stayed
        above the tolerance.
    """
    shape = x.shape
    old = x.double().reshape(-1, shape[-1])
    grad = gradient.double().reshape_as(old)
    u = U.double().reshape(-1, 3, shape[-1])
    d = ridge.double().reshape(-1, 1)
    eye = torch.eye(3, dtype=u.dtype, device=u.device)[None]
    b = (u @ old[..., None]).squeeze(-1)
    w = torch.linalg.solve(
        u @ u.transpose(-1, -2) + d[..., None] * eye, (u @ grad[..., None])
    ).squeeze(-1)
    base = d * old + grad
    tolerance = 1e-10 * (
        (u.abs() @ grad.abs()[..., None]).squeeze(-1).norm(dim=-1) + d[:, 0] * b.norm(dim=-1)
    ).clamp_min(1e-300)
    for _ in range(max_iterations):
        pos = (base - (u.transpose(-1, -2) @ w[..., None]).squeeze(-1)).clamp_min(0)
        residual = d * (w + b) - (u @ pos[..., None]).squeeze(-1)
        done = residual.norm(dim=-1) <= tolerance
        if bool(done.all()):
            break
        active = pos > 0
        jac = (u * active[:, None]) @ u.transpose(-1, -2) + d[..., None] * eye
        direction = torch.linalg.solve(jac, -residual[..., None]).squeeze(-1)
        direction = torch.where(done[:, None], 0.0, direction)
        projected = (u.transpose(-1, -2) @ direction[..., None]).squeeze(-1)
        # Line search on phi(w) = d/2 |w + b|^2 + 1/2 |pos(w)|^2 (its gradient is the
        # residual). Its change along the direction is s r^T direction
        # + d/2 s^2 |direction|^2 + sum(rem), rem = p(trial) - p(raw) + max(raw, 0) displacement
        # with p(t) = max(t, 0)^2 / 2, written per case (as cuda_kernels._prox32) so that no two
        # large squares cancel: near the solution that rounding would fail the Armijo test.
        raw = base - (u.transpose(-1, -2) @ w[..., None]).squeeze(-1)
        directional = (residual * direction).sum(-1, keepdim=True)
        step = torch.ones_like(d)
        for _ in range(24):
            displacement = step * projected
            trial = raw - displacement
            rem = torch.where(
                raw > 0,
                torch.where(
                    trial >= 0,
                    0.5 * displacement.square(),
                    raw * (displacement - 0.5 * raw),
                ),
                0.5 * trial.clamp_min(0).square(),
            )
            difference = (
                step * directional
                + 0.5 * d * step.square() * direction.square().sum(-1, keepdim=True)
                + rem.sum(-1, keepdim=True)
            )
            accepted = difference <= 1e-4 * step * directional
            if bool(accepted.all()):
                break
            step = torch.where(accepted, step, step * 0.5)
        w += step * direction
    result = (base - (u.transpose(-1, -2) @ w[..., None]).squeeze(-1)).clamp_min(0) / d
    residual = d * (w + b) - (u @ (d * result)[..., None]).squeeze(-1)
    failed = ~(residual.norm(dim=-1) <= tolerance)
    return result.reshape(shape).to(x), failed.reshape(shape[:-1])


def largest_eigenvalue_3x3(h):
    """Return the largest eigenvalue of symmetric 3x3 matrices h [..., 3, 3], as [..., 1].

    The closed form avoids a batched eigensolver, whose batch size is limited on the GPU.
    """
    q = h.diagonal(dim1=-2, dim2=-1).mean(-1)
    a = h[..., 0, 0] - q
    b = h[..., 1, 1] - q
    c = h[..., 2, 2] - q
    d = h[..., 0, 1]
    e = h[..., 0, 2]
    f = h[..., 1, 2]
    p = ((a * a + b * b + c * c + 2 * (d * d + e * e + f * f)) / 6).sqrt()
    scale = p.clamp_min(torch.finfo(h.dtype).tiny)
    a, b, c, d, e, f = (v / scale for v in (a, b, c, d, e, f))
    r = ((a * b * c + 2 * d * e * f - a * f * f - b * e * e - c * d * d) / 2).clamp(-1, 1)
    return (q + 2 * p * torch.cos(torch.acos(r) / 3))[..., None]


class GammaBlockMetric:
    """Step of the gamma multipliers of each neuron in the metric `H = ridge I + U^T U`.

    The gamma multipliers of a neuron enter K only through its g, r and m: the rows of `U`
    [3, 2 (q - 1)], each weighted by the square root of (dual step sizes times row sums of |K|)
    of the rows it feeds. H dominates the gamma part of `K^T Sigma K` without the small diagonal
    step of a neuron with many quadratic bound pairs. Gamma is divided by sqrt(T) first. With other
    variables present (sectors or betas), U is scaled by sqrt(2) and their step sizes by 0.81 / 2.
    """

    def __init__(self, problem, T, sigma):
        """Build U and the ridge per layer; modifies `T` in place."""
        self.problem = problem
        self.fp32 = T.is_cuda and T.dtype == torch.float32
        dtype = torch.float32 if self.fp32 else torch.float64
        has_betas = any(b['loc'].shape[-1] for b in problem.beta)
        self.has_other_variables = (
            any(d['sector_Z_tilde'].shape[-1] for d in problem.data) or has_betas
        )
        self.blocks = self._blocks(problem, T, sigma, dtype)
        self.failures = T.new_zeros(())
        self.warm = (
            [torch.zeros((*u.shape[:-2], 3), device=T.device, dtype=dtype) for u, _ in self.blocks]
            if self.fp32
            else []
        )
        if self.has_other_variables:
            # |K_gamma x + K_other s|^2 <= 2 |K_gamma x|^2 + 2 |K_other s|^2.
            for i in range(len(problem.data)):
                for v in problem.unpack(T, i)[:3]:
                    v.mul_(0.81 / 2)
            for sl in problem.beta_layout:
                T[:, sl].mul_(0.81 / 2)
            if has_betas:
                for sl in problem.eta_layout:
                    T[:, sl].mul_(0.81 / 2)

    @staticmethod
    def _gamma_rows(problem, T, dtype):
        """Return the gamma entries of g, r and m of every layer, in units of sqrt(T).

        Returns:
            Per layer the unit rows [..., 3, 2 (q - 1)] and their norms [..., 3].
        """
        unit_rows, norms = [], []
        for i, (gc, rc, mc, _, _) in enumerate(problem.coefficients):
            j = problem.data[i]['sector_Z_tilde'].shape[-1]
            scale = torch.cat(problem.unpack(T, i)[-2:], -1).to(dtype).sqrt()
            b = (
                torch.stack([gc[..., 2 * j :], rc[..., 2 * j :], mc[..., 2 * j :]], -2).to(dtype)
                * scale[..., None, :]
            )
            norm = b.norm(dim=-1).clamp_min(1e-30)
            unit_rows.append(b / norm[..., None])
            norms.append(norm)
        return unit_rows, norms

    def _blocks(self, problem, T, sigma, dtype):
        """Return `(U, ridge)` of every layer."""
        n = len(problem.data)
        unit_rows, scales = self._gamma_rows(problem, T, dtype)

        def apply(i, value, adjoint=False):
            link = problem.absolute_links[i]
            operation = link.adjoint if adjoint else link.apply
            return operation(value.to(T)).to(dtype)

        # Row sums of |K| restricted to gamma, through the links |W|.
        row_sums = [u[..., 1].clone() for u in scales]
        incoming_rows = [apply(i + 1, scales[i + 1][..., 0]) for i in range(n - 1)]
        for i in range(n - 1):
            row_sums[i] += incoming_rows[i]
        root = apply(0, scales[0][..., 0])
        # The weights of the three rows: (dual step) * (row sum) of the rows of K that g, r and m
        # feed. The ridge is a fraction of the largest eigenvalue of U U^T, which bounds the
        # condition number of H.
        blocks = []
        for i, b in enumerate(unit_rows):
            previous = (
                sigma[-1].to(dtype) * root if i == 0 else sigma[i - 1].to(dtype) * row_sums[i - 1]
            )
            if i:
                previous = previous + sigma[2 * n + i - 1].to(dtype) * incoming_rows[i - 1]
            dg = scales[i][..., 0] * apply(i, previous, True)
            dr = scales[i][..., 1] * sigma[i].to(dtype) * row_sums[i]
            row_weight = problem.data[i]['rows'].gamma_step_weight(sigma[n + i])
            dz = scales[i][..., 2].square() * row_weight.to(dtype)
            weights = torch.stack([dg, dr, dz], -1)
            u = weights.clamp_min(0).sqrt()[..., None] * b
            if self.has_other_variables:
                u = u * 2**0.5
            largest = largest_eigenvalue_3x3(u @ u.transpose(-1, -2)).clamp_min(1e-20)
            ridge = largest * torch.finfo(torch.float32).eps ** (1 / 3 if self.fp32 else 0.5)
            # Margin: ||Sigma^(1/2) K H^(-1/2)|| <= 0.9.
            blocks.append((u / 0.9, ridge / 0.81))
        return blocks

    def update(self, old, gradient, out, T):
        """Overwrite the gamma blocks of `out` (x after the diagonal prox) with the block step.

        `old` is x before the step and `gradient` is `linear - K^T y`, both [rows, size].
        """
        for i, (u, ridge) in enumerate(self.blocks):
            scale = torch.cat(self.problem.unpack(T, i)[-2:], -1).sqrt()
            x = torch.cat(self.problem.unpack(old, i)[-2:], -1) / scale
            g = torch.cat(self.problem.unpack(gradient, i)[-2:], -1) * scale
            if self.fp32:
                from ..cuda_kernels import block_prox_fp32

                value, failed, _ = block_prox_fp32(x, g, u, ridge, self.warm[i])
            else:
                value, failed = block_prox_cpu(x, g, u, ridge)
            self.failures.add_(failed.sum())
            value = value * scale
            gl, gu = self.problem.unpack(out, i)[-2:]
            f = gl.shape[-1]
            gl.copy_(value[..., :f])
            gu.copy_(value[..., f:])
        return out

    def mutable_state(self):
        """Return the tensors `update` modifies (saved and restored around a graph capture)."""
        return [self.failures] + self.warm

    def residual(self, delta, diagonal_metric, T, dim):
        """Measure a change `delta` of (x, y) in the metric of the iteration.

        This is the Anderson residual: the diagonal metric, except that a gamma block gives
        `sqrt(ridge) gamma` and `U gamma` (gamma in units of sqrt(T)).
        """
        weighted = delta * diagonal_metric
        extra = []
        for i, (u, ridge) in enumerate(self.blocks):
            scale = torch.cat(self.problem.unpack(T, i)[-2:], -1).sqrt()
            value = torch.cat(self.problem.unpack(delta[:, :dim], i)[-2:], -1) / scale
            aggregate = (u.to(value) @ value[..., None]).squeeze(-1)
            extra.append(aggregate.flatten(1))
            gl, gu = self.problem.unpack(weighted[:, :dim], i)[-2:]
            gl.mul_(ridge.to(gl).sqrt())
            gu.mul_(ridge.to(gu).sqrt())
        return torch.cat([weighted] + extra, -1)


# ----------------------------------------------------------------------
# The saddle-point problem and the PDHG run
# ----------------------------------------------------------------------
def _capture_stream(device):
    """Return the reusable side stream of `device` for CUDA-graph capture."""
    return _stream_of(torch.device(device))


@lru_cache(maxsize=None)
def _stream_of(device):
    return torch.cuda.Stream(device=device)


class SplitBoundProblem:
    """One problem (problem.py) in the scaled variables of the iterations.

    `rows` problems, one per entry of the leading shape of `coefficient`, are solved together;
    every tensor has `rows` as its first axis. x is [rows, size]: per layer the blocks lambda, e,
    Omega [neurons, sectors] and gamma_l, gamma_u [neurons, pairs - 1] (`layout`, `unpack`),
    then per layer eta [ellipsoids with a free multiplier] and beta [splits]. A multiplier is
    scale * x, so that the columns of K have comparable sizes. The range pair has no variable: it
    takes what is left of the coefficient (`decode`). `data[i]` holds the constraints of
    layer i, `coefficients[i]` its entries of K (`_columns`) and `links[i]` the affine map
    in front of it (`apply`: `W_i^T g`).
    """

    def __init__(self, problem, coefficient, states=None, matrix_dual=True):
        """Build the problem for `coefficient` on the last activation layer.

        Args:
            problem: problem.SDPProblem.
            coefficient: Objective coefficient, [*leading, outputs].
            states: Optional {layer name: multipliers} to start from; without it the start is
                the CROWN bound (the first quadratic bound pair).
            matrix_dual: Use matrix duals for the affine-image form (split-PDHG); False builds
                rows.GramRows for Adam.
        """
        self.matrix_dual = matrix_dual
        if problem.input_norm not in (2, math.inf):
            raise NotImplementedError('Split SDP requires an L2 or box root.')
        if any(layer.domain.d.shape[-2] < layer.form.first_free for layer in problem.layers):
            raise NotImplementedError(
                'The ellipsoid form needs an ellipsoid.')

        self.problem, self.coefficient = problem, coefficient
        self.leading = coefficient.shape[:-1]
        self.rows = math.prod(self.leading)
        self.links = [layer.link for layer in problem.layers]
        # |W|, for the row and column sums of |K| that set the step sizes.
        self.absolute_links = [link.absolute() for link in self.links]
        self.c = coefficient.reshape(self.rows, -1)
        self.nominal = self.expand(problem.xhat, 1)
        self.root_support = RootSupport(
            problem.input_norm,
            problem.rho,
            self.leading,
            self.nominal.shape[-1],
            dtype=coefficient.dtype,
            device=coefficient.device,
        )
        self.radius = self.root_support.radius
        self.base_constant = self.expand(
            torch.as_tensor(
                problem.output_bias, device=coefficient.device, dtype=coefficient.dtype
            ),
            0,
        ).clone()
        if any(layer.constraints.quadratic_bounds.anchor is None for layer in problem.layers):
            raise ValueError('The optimizer needs anchored quadratic bounds.')

        # 1. The constraints of every layer and the position of its variables.
        self.data = [self._layer_data(layer) for layer in problem.layers]
        for layer, d in zip(problem.layers, self.data):
            # A stored scale l of M: the affine image at the l the states were solved for.
            state = (states or {}).get(layer.name)
            if state is not None and state.log_l is not None:
                if not isinstance(d['rows'], GramRows):
                    raise NotImplementedError('A stored scale of M needs the Adam optimizer.')
                d['rows'].attach(self.expand(state.log_l, 1), 0.0)
        size = self._variable_layout()
        # 2. The starting point.
        self.initial = coefficient.new_zeros(self.rows, size)
        self._fill_initial(states)
        # 3. The entries of K and the linear part of the objective.
        self.coefficients = [self._columns(d) for d in self.data]
        self.linear = self._linear_objective()
        self.constant = self._constant()

    def _layer_data(self, layer):
        """Return `data[i]`: the constraints of one layer as [rows, ...] tensors, and scales.

        `d` [n] are the units of its row: the semi-axes of the first ellipsoid,
        `sqrt(kappa)` (shared affine image) or `|a W_i|` (residual per neuron).
        """
        d = {
            name: self.expand(getattr(layer.constraints.quadratic_bounds, name), 2).clone()
            for name in (
                'C_lower',
                'P_lower',
                'Q_lower',
                'C_upper',
                'P_upper',
                'Q_upper',
            )
        }
        # The share of pair 0 in the CROWN lower line, [rows, n], if it is not pair 0 itself
        # (theorem.general.QuadraticBounds.crown_weight).
        weight = layer.constraints.quadratic_bounds.crown_weight
        d['crown_weight'] = None if weight is None else self.expand(weight, 2)[..., 0]
        # The rows of the form of the layer (optimize/rows.py). The ellipsoids from
        # `form.first_free` on have a free multiplier.
        rows = layer_rows(layer, self, self.matrix_dual)
        d['rows'] = rows
        d.update(zhat=self.expand(layer.domain.zhat, 1), d=rows.units)
        self._free_ellipsoid_data(d, layer)
        self._sector_data(d, layer)
        self._quadratic_bound_data(d, layer)
        self._sector_scales(d)
        return d

    def _free_ellipsoid_data(self, d, layer):
        """Add the entries of the ellipsoids with a free multiplier eta to `d`.

        Ellipsoid k with semi-axes d_k and multiplier eta_k covers eta_k / d_k^2 and costs
        eta_k / 2; in units of the row, its row `eta_m` is eta_k * (axes / d_k)^2.
        """
        extra = self.expand(layer.domain.d[..., layer.form.first_free:, :], 2)
        if bool(((extra <= 0) & (d['d'][:, None, :] > 0)).any()):
            raise ValueError('Additional ellipsoids must have positive axes on active coordinates.')
        ratio = (
            d['d'][:, None, :].square()
            / torch.where(extra > 0, extra, torch.ones_like(extra)).square()
        )
        d['eta_scale'] = 0.1 / ratio.amax(-1).clamp_min(0.001)
        d['eta_m'] = ratio * d['eta_scale'][..., None]
        d['eta_h'] = -0.5 * d['eta_scale']

    def _sector_data(self, d, layer):
        """Add the sectors of the layer to `d`.

        A layer without sectors keeps empty blocks, so that K has the same form for every layer.
        """
        sectors = layer.constraints.sectors
        if sectors is None or sectors.Z_tilde.shape[-1] == 0:
            empty = d['Q_lower'][..., :0]
            d.update(
                sector_Z_tilde=empty,
                sector_values=empty,
                sector_mid_slope=empty,
                sector_half_width=empty,
                sector_value_error=empty,
            )
        else:
            d.update(
                sector_Z_tilde=self.expand(sectors.Z_tilde, 2),
                sector_values=self.expand(sectors.sigma_Z, 2),
                sector_mid_slope=self.expand(
                    0.5 * (sectors.A_lower + sectors.A_upper), 2
                ),
                sector_half_width=self.expand(
                    0.5 * (sectors.A_upper - sectors.A_lower).abs(), 2
                ),
            )
            value_error = sectors.sigma_error
            d['sector_value_error'] = (
                torch.zeros_like(d['sector_values'])
                if value_error is None
                else self.expand(value_error, 2)
            )
        d['center_offset'] = d['zhat'][..., None] - d['sector_Z_tilde']

    def _quadratic_bound_data(self, d, layer):
        """Add the quadratic bounds of the layer at the centre, and the scales of gamma, to `d`.

        The bounds are on sigma(z) - sigma(a) in powers of z - a
        (theorem.general.QuadraticBounds); sigma(a) and the bound of its rounding error are kept
        apart.
        """
        d['anchor_value'] = self.expand(layer.constraints.quadratic_bounds.anchor_value, 2)[..., 0]
        d['anchor_value_error'] = self.expand(
            layer.constraints.quadratic_bounds.anchor_value_error, 2)[..., 0]
        # The last pair is the range [Q_lower, Q_upper] of sigma.
        d['range_mid_relative'] = 0.5 * (d['Q_lower'][..., -1] + d['Q_upper'][..., -1])
        d['range_mid'] = d['anchor_value'] + d['range_mid_relative']
        d['range_half_width'] = 0.5 * (d['Q_upper'][..., -1] - d['Q_lower'][..., -1])
        anchor = self.expand(layer.constraints.quadratic_bounds.anchor, 2)
        d_safe = d['d'].clamp_min(0.001)[..., None]
        for side in ('lower', 'upper'):
            slope, value = self._quadratic_at_center(d, side, anchor)
            d[f'P_{side}_at_center'], d[f'{side}_value_at_center'] = slope, value
            # Scale of gamma: 0.1 over the size of this quadratic bound on the ellipsoid.
            d[f'Gamma_{side}_scale'] = 0.1 / (
                d[f'C_{side}'][..., :-1].abs() * d_safe.square()
                + slope.abs() * d_safe
                + value.abs()
                + d['range_half_width'][..., None]
            ).clamp_min(0.001)

    @staticmethod
    def _sector_scales(d):
        """Add the scales of the sector variables (from their columns of K) to `d`."""
        d_safe = d['d'].clamp_min(0.001)
        d['Lambda_scale'] = 0.1 / d_safe.square()[..., None]
        d['e_scale'] = 0.1 / d_safe[..., None]
        d['Omega_scale'] = 0.1 / (
            d_safe[..., None] * d['sector_half_width']
            + d['range_half_width'][..., None]
            + (
                d['sector_values']
                - d['range_mid_relative'][..., None]
                + d['sector_mid_slope'] * d['center_offset']
            ).abs()
        ).clamp_min(0.001)

    @staticmethod
    def _quadratic_at_center(d, side, anchor):
        """Return slope and value at the centre of one side's quadratic bounds, [rows, n, q - 1].

        With `t = centre - anchor`: slope `P + C t` and value `Q + P t + C t^2 / 2` minus
        `range_mid_relative`; the range pair is left out.
        """
        C, slope, bias = (
            d[f'{letter}_{side}'][..., :-1] for letter in 'CPQ'
        )
        offset = d['zhat'][..., None] - anchor
        return (
            slope + C * offset,
            bias
            + slope * offset
            + 0.5 * C * offset.square()
            - d['range_mid_relative'][..., None],
        )

    def _variable_layout(self):
        """Assign every variable its position in x and return the size of x.

        Sets `layout` (per layer, (slice, shape) of lambda, e, Omega, gamma_l, gamma_u),
        `eta_layout`, `beta_layout` and `beta` (the split constraints of every layer).
        """
        total = 0
        self.layout = []
        for d in self.data:
            n, j = d['sector_Z_tilde'].shape[-2:]
            f = d['P_lower_at_center'].shape[-1]
            layout = []
            for shape in ((n, j), (n, j), (n, j), (n, f), (n, f)):
                size = math.prod(shape)
                layout.append((slice(total, total + size), shape))
                total += size
            self.layout.append(layout)
        self.eta_layout = []
        for d in self.data:
            size = d['eta_scale'].shape[-1]
            self.eta_layout.append(slice(total, total + size))
            total += size
        # A split constraint sign * (z[loc] - threshold) >= 0 (constraints.layer.capture_beta)
        # with multiplier beta >= 0 adds -sign * beta to g[loc] and sign * beta * threshold to
        # the objective.
        self.beta, self.beta_layout = [], []
        for layer, d in zip(self.problem.layers, self.data):
            params = getattr(layer, 'split_beta_params', None)
            if params is None:
                loc = torch.empty(self.rows, 0, dtype=torch.long, device=self.c.device)
                sign = threshold = self.c.new_zeros(self.rows, 0)
            else:
                loc, sign, threshold = (self.expand(v, 1) for v in params)
            scale = 0.1 / d['d'].gather(-1, loc).clamp_min(0.001)
            self.beta.append(
                dict(
                    loc=loc, sign=sign, threshold=threshold, scale=scale, coefficient=-sign * scale
                )
            )
            self.beta_layout.append(slice(total, total + loc.shape[-1]))
            total += loc.shape[-1]
        return total

    def _fill_initial(self, states):
        """Write the starting point into `initial`, from the output layer backwards.

        A layer with a state starts from its multipliers; otherwise from the CROWN bound: the
        coefficient on its output goes to the first quadratic bound pair, positive part lower and
        negative part upper (with `crown_weight`, pair 0 takes that share of the positive part).
        """
        problem = self.problem
        for i, layer in enumerate(problem.layers):
            state = None if states is None else states.get(layer.name)
            if state is not None and state.split_beta is not None:
                beta = self.expand(state.split_beta, 1)
                if beta.shape != self.beta[i]['scale'].shape:
                    raise ValueError('Warm beta must use the current native split history.')
                self.initial[:, self.beta_layout[i]].copy_(beta / self.beta[i]['scale'])
        incoming = self.c
        for i in reversed(range(len(self.data))):
            d = self.data[i]
            lam, e, Omega, gl, gu = self.unpack(self.initial, i)
            state = None if states is None else states.get(problem.layers[i].name)
            if state is None:
                positive = incoming.clamp_min(0)
                if d['crown_weight'] is not None:
                    positive = positive * d['crown_weight']
                gl[..., 0].copy_(positive / d['Gamma_lower_scale'][..., 0])
                gu[..., 0].copy_((-incoming).clamp_min(0) / d['Gamma_upper_scale'][..., 0])
            else:
                if d['sector_Z_tilde'].shape[-1]:
                    lam.copy_(self.expand(state.Lambda, 2) / d['Lambda_scale'])
                    e.copy_(self.expand(state.e, 2) / d['e_scale'])
                    Omega.copy_(self.expand(state.Omega, 2) / d['Omega_scale'])
                # The state also holds the multipliers of the range pair,
                # which are not variables here.
                gl.copy_(self.expand(state.Gamma_lower, 2)[..., :-1] / d['Gamma_lower_scale'])
                gu.copy_(self.expand(state.Gamma_upper, 2)[..., :-1] / d['Gamma_upper_scale'])
                free_eta = getattr(state, 'eta', None)
                if free_eta is not None and d['eta_scale'].shape[-1]:
                    size = d['eta_scale'].shape[-1]
                    if free_eta.shape[-1] > size:
                        raise ValueError('Warm eta cannot discard existing additional ellipsoids.')
                    # Ellipsoids added since the state was stored start at zero.
                    if free_eta.shape[-1] < size:
                        free_eta = torch.nn.functional.pad(free_eta, (0, size - free_eta.shape[-1]))
                    self.initial[:, self.eta_layout[i]].copy_(
                        self.expand(free_eta, 1) / d['eta_scale']
                    )
            incoming = self.links[i].apply(self._g_of_multipliers(self.initial, i))
        return self.initial

    def _g_of_multipliers(self, x, i):
        """Return g of layer i from the multipliers, for the start before `coefficients` exist.

        The same as `features(x, i)[0]` up to rounding.
        """
        d = self.data[i]
        lam, e, Omega, gl, gu = self.unpack(x, i)
        lam, e, Omega, gl, gu = (
            lam * d['Lambda_scale'],
            e * d['e_scale'],
            Omega * d['Omega_scale'],
            gl * d['Gamma_lower_scale'],
            gu * d['Gamma_upper_scale'],
        )
        g = (e + d['sector_mid_slope'] * Omega - lam * d['center_offset']).sum(-1) + (
            d['P_lower_at_center'] * gl - d['P_upper_at_center'] * gu
        ).sum(-1)
        return self.with_beta(g, x, i)

    def _columns(self, d):
        """Return `coefficients[i] = (gc, rc, mc, glc, mlc)`, the entries of K of one layer.

        Per neuron, at the centre (off = centre - sector anchor, mid = middle sector slope, P' and
        C the slope at the centre and the curvature of a quadratic bound), with the scales included:

            g = sum_s (e + mid Omega - off lambda) + sum_q (P'_l gamma_l - P'_u gamma_u)
            r = sum_s Omega + sum_q (gamma_l - gamma_u)
            m = d^2 (sum_s lambda + sum_q (C_u gamma_u - C_l gamma_l))
        """
        n, j = d['sector_Z_tilde'].shape[-2:]
        es, os = d['e_scale'].expand(-1, n, j), d['Omega_scale']
        gls, gus = d['Gamma_lower_scale'], d['Gamma_upper_scale']
        zero = torch.zeros_like(es)
        gc = torch.cat(
            (
                es,
                d['sector_mid_slope'] * os,
                d['P_lower_at_center'] * gls,
                -d['P_upper_at_center'] * gus,
            ),
            -1,
        )
        rc = torch.cat((zero, os, gls, -gus), -1)
        mc = d['d'].square()[..., None] * torch.cat(
            (
                zero,
                zero,
                -d['C_lower'][..., :-1] * gls,
                d['C_upper'][..., :-1] * gus,
            ),
            -1,
        )
        ls = d['Lambda_scale']
        glc = -d['center_offset'] * ls
        mlc = d['d'].square()[..., None] * ls
        return gc, rc, mc, glc, mlc

    def _affine_image(self, i):
        """Return `W_i v + b_i`, [rows, n], at the expansion point v of the layer before.

        v is the middle of its range of sigma, or the centre of the input set for i = 0.
        """
        previous = self.nominal if i == 0 else self.data[i - 1]['range_mid']
        return self.links[i].forward(previous)

    def _linear_objective(self):
        """Return the linear part of the objective, [rows, size].

        Each layer is expanded around its centre and the layer before around the middle v of its
        range. A variable contributes `drift = W_i v + b_i - centre` times its entry of g, plus
        its constant term at the centre: `off` for e, `sigma(anchor) - range_mid + mid off`
        for Omega, `-off^2 / 2` for lambda, `+-(quadratic bound value - range_mid)` for
        gamma_l and gamma_u, `eta_h` for eta and `beta_linear` for beta.
        """
        parts = []
        for i, (d, (gc, _, _, glc, _)) in enumerate(zip(self.data, self.coefficients)):
            n, j = d['sector_Z_tilde'].shape[-2:]
            es, os = d['e_scale'].expand(-1, n, j), d['Omega_scale']
            gls, gus = d['Gamma_lower_scale'], d['Gamma_upper_scale']
            ls = d['Lambda_scale']
            drift = self._affine_image(i) - d['zhat']
            local = drift[..., None] * gc
            local[..., :j] += d['center_offset'] * es
            local[..., j : 2 * j] += (
                d['sector_values']
                - d['range_mid_relative'][..., None]
                + d['sector_mid_slope'] * d['center_offset']
            ) * os
            f = gls.shape[-1]
            local[..., 2 * j : 2 * j + f] += d['lower_value_at_center'] * gls
            local[..., 2 * j + f :] -= d['upper_value_at_center'] * gus
            parts.append(
                (
                    drift[..., None] * glc - 0.5 * d['center_offset'].square() * ls,
                    local,
                )
            )
        return self.pack(parts, [d['eta_h'] for d in self.data], self.beta_linear())

    def _constant(self):
        """Return the part of the objective that does not depend on x, [rows].

        The output bias plus the coefficient times the middle of the last range, minus the rounding
        error of its anchor values.
        """
        return (
            self.base_constant
            + (self.c * self.data[-1]['range_mid']).sum(-1)
            - (self.c.abs() * self.data[-1]['anchor_value_error']).sum(-1)
        )

    def rebuild_linear(self):
        """Recompute `linear` and `constant` in place after the intercepts in `data` changed.

        K and the scales stay. Recomputing from `data`, not by differences, does not accumulate
        rounding errors over repeated tightening.
        """
        self.linear.copy_(self._linear_objective())
        self.constant.copy_(self._constant())

    def beta_linear(self):
        """Return the objective coefficients of the beta variables, one tensor per layer.

        The split `sign * (z[loc] - threshold) >= 0` expanded around `p = (W_i v + b_i)[loc]`
        gives `-sign * (p - threshold)` per unit of beta.
        """
        values = []
        for i, b in enumerate(self.beta):
            if b['loc'].shape[-1] == 0:
                values.append(b['coefficient'])
                continue
            predicted = self._affine_image(i)
            values.append(b['coefficient'] * (predicted.gather(-1, b['loc']) - b['threshold']))
        return values

    def beta_g(self, x, i, absolute=False):
        """Return the contribution of the beta variables of layer i to g, [rows, neurons].

        `x=None` gives one unit of every variable; `absolute` the absolute coefficients.
        """
        b = self.beta[i]
        if b['loc'].shape[-1] == 0:
            return 0
        coeff = b['coefficient'].abs() if absolute else b['coefficient']
        value = coeff if x is None else coeff * x[:, self.beta_layout[i]]
        return torch.zeros_like(self.data[i]['zhat']).scatter_add(-1, b['loc'], value)

    def with_beta(self, g, x, i):
        """Return g plus the contribution of the beta variables of layer i."""
        return g + self.beta_g(x, i) if self.beta[i]['loc'].shape[-1] else g

    def expand(self, tensor, tail):
        """Broadcast over the leading shape and flatten it: [rows, *last `tail` axes]."""
        shape = tensor.shape[-tail:] if tail else ()
        return torch.broadcast_to(tensor, (*self.leading, *shape)).reshape(self.rows, *shape)

    def unpack(self, x, i):
        """Return the blocks (lambda, e, Omega, gamma_l, gamma_u) of layer i as views into x."""
        return [x[:, sl].reshape(self.rows, *shape) for sl, shape in self.layout[i]]

    def pack(self, blocks, etas=None, betas=None):
        """Join per-layer `(lambda, local)` blocks, etas and betas into [rows, size].

        `local` holds e, Omega, gamma_l and gamma_u on its last axis; missing etas or betas are
        zero.
        """
        pieces = []
        for i, (lam, local) in enumerate(blocks):
            pieces.append(lam.flatten(1))
            pieces.extend(
                p.flatten(1)
                for p in local.split([shape[-1] for _, shape in self.layout[i][1:]], -1)
            )
        if etas is None:
            etas = [pieces[0].new_zeros(self.rows, d['eta_scale'].shape[-1]) for d in self.data]
        if betas is None:
            betas = [pieces[0].new_zeros(self.rows, b['loc'].shape[-1]) for b in self.beta]
        return torch.cat(pieces + [v for v in etas + betas if v.shape[-1]], -1)

    def features(self, x, i):
        """Return `(g, r, m)` of layer i at x, each [rows, neurons].

        See `_columns`; g includes eta and beta. It uses the stored `coefficients`, as `KT`
        does, so that K and KT are transposes of each other also after rounding.
        """
        gc, rc, mc, glc, mlc = self.coefficients[i]
        lam, *local = self.unpack(x, i)
        local = torch.cat(local, -1)
        return (
            self.with_beta((gc * local).sum(-1) + (glc * lam).sum(-1), x, i),
            (rc * local).sum(-1),
            (mc * local).sum(-1) + (mlc * lam).sum(-1),
        )

    def K(self, x):
        """Apply the linear map of the saddle-point problem, as row blocks.

        With n layers and `features`, the blocks are:

            [i]       r_i - W_{i+1}^T g_{i+1} (last layer: r_i - c), bounded by the range pair
            [n + i]   m_i - eta_m^T eta, what is left to the rows of the form (`lift`)
            [2n + i]  W_{i+1}^T g_{i+1} (i < n - 1), bounded by the rounding of the anchor values
            [-1]      W_1^T g_1, bounded by the support function of the input set
        """
        values = [self.features(x, i) for i in range(len(self.data))]
        gs, rs, ms = map(list, zip(*values))
        for i, d in enumerate(self.data):
            if d['eta_scale'].shape[-1]:
                ms[i] = ms[i] - (d['eta_m'] * x[:, self.eta_layout[i], None]).sum(-2)
        incoming = [self.links[i + 1].apply(gs[i + 1]) for i in range(len(rs) - 1)]
        for i in range(len(rs) - 1):
            rs[i] = rs[i] - incoming[i]
        rs[-1] = rs[-1] - self.c
        ms = [d['rows'].lift(m) for m, d in zip(ms, self.data)]
        return rs + ms + incoming + [self.links[0].apply(gs[0])]

    def KT(self, y):
        """Apply the transpose of `K` (without `c`): row blocks y -> [rows, size]."""
        count = len(self.data)
        y = list(y)
        for i in range(count):
            y[count + i] = self.data[i]['rows'].adjoint(y[count + i])
        result, betas, etas = [], [], []
        for i, (gc, rc, mc, glc, mlc) in enumerate(self.coefficients):
            dg = self.links[0].adjoint(y[-1]) if i == 0 else -self.links[i].adjoint(y[i - 1])
            if i:
                dg = dg + self.links[i].adjoint(y[2 * count + i - 1])
            etas.append(-(self.data[i]['eta_m'] * y[count + i][:, None, :]).sum(-1))
            b = self.beta[i]
            betas.append(dg.gather(-1, b['loc']) * b['coefficient'])
            result.append(
                (
                    y[count + i][..., None] * mlc + dg[..., None] * glc,
                    y[i][..., None] * rc + y[count + i][..., None] * mc + dg[..., None] * gc,
                )
            )
        return self.pack(result, etas, betas)

    def objective(self, x):
        """Return the bound of the multipliers x, [rows].

        With the row blocks of `K`, the bound is

            constant + <linear, x> - sum (|e| + half_width |Omega|)^2 / (2 lambda)
              - sum sector_value_error |Omega| - sum <range_half_width, |K[i]|>
              - sum term_i(K[n + i]) / 2 - sum <anchor_value_error, |K[2n + i]|> - support(K[-1]).

        It is valid for any x with nonnegative lambda, gamma, eta and beta; lambda = 0 with a
        nonzero e or half_width * Omega gives -inf.
        """
        features = self.K(x)
        count = len(self.data)
        value = self.constant + (x * self.linear).sum(-1)
        for i, d in enumerate(self.data):
            lam, e, Omega, _, _ = self.unpack(x, i)
            lam = lam * d['Lambda_scale']
            mass = (e * d['e_scale']).abs() + d['sector_half_width'] * (
                Omega * d['Omega_scale']
            ).abs()
            safe = torch.where(lam > 0, lam, torch.ones_like(lam))
            penalty = torch.where(
                lam > 0,
                0.5 * mass.square() / safe,
                torch.where(mass == 0, torch.zeros_like(mass), torch.full_like(mass, torch.inf)),
            )
            value = (
                value - penalty.sum((-1, -2)) - (features[i].abs() * d['range_half_width']).sum(-1)
            )
            value = value - (d['sector_value_error'] * (Omega * d['Omega_scale']).abs()).sum(
                (-1, -2)
            )
            value = value - 0.5 * d['rows'].value(features[count + i])
            if i < count - 1:
                value = value - (features[2 * count + i].abs() * d['anchor_value_error']).sum(-1)
        return value - self.root_support.support(features[-1])

    def steps(self, balance=10.0):
        """Return the step sizes: T [rows, size] for x and a list Sigma (as `K`) for y.

        Diagonal preconditioning (Pock and Chambolle, 2011) with the rows of K weighted by the
        size u_i of the set of their dual variable, `T_j = 0.9 balance / sum_i |K_ij| u_i` and
        `Sigma_i = 0.9 u_i / (balance sum_j |K_ij|)`, so `||Sigma^(1/2) K T^(1/2)|| <= 0.9`.
        The input rows have one step per problem: projecting onto an L2 ball needs an isotropic
        metric.
        """
        # 1. Absolute row sums of K.
        rows_r, rows_m, rows_anchor = [], [], []
        for i, (gc, rc, mc, glc, mlc) in enumerate(self.coefficients):
            row = rc.abs().sum(-1)
            if i + 1 < len(self.data):
                ng, _, _, nl, _ = self.coefficients[i + 1]
                incoming_row = self.absolute_links[i + 1].apply(
                    ng.abs().sum(-1) + nl.abs().sum(-1) + self.beta_g(None, i + 1, True)
                )
                row = row + incoming_row
                rows_anchor.append(incoming_row)
            rows_r.append(row)
            rows_m.append(
                mc.abs().sum(-1)
                + mlc.expand_as(glc).abs().sum(-1)
                + self.data[i]['eta_m'].abs().sum(-2)
            )
        gc, _, _, glc, _ = self.coefficients[0]
        root_row = self.absolute_links[0].apply(
            gc.abs().sum(-1) + glc.abs().sum(-1) + self.beta_g(None, 0, True)
        )
        root_row = root_row.amax(-1, keepdim=True).expand_as(root_row)
        dual = [
            0.9 / balance / row.clamp_min(1e-12)
            for row in rows_r + rows_m + rows_anchor + [root_row]
        ]
        # 2. The size of the set of every dual variable, and the column sums
        #    of |K| weighted by them.
        count = len(self.data)
        units = [d['range_half_width'].clamp_min(1e-4) for d in self.data]
        # Sizes: range_half_width (allocation rows); for the rows of the form the mean
        # coordinate of the simplex of mass 1/2, or for a matrix dual (residual per neuron)
        # (sum_j |V_ij|)^2 entries of size 1/(2 n_in); the anchor errors; the input radius.
        units += [d['rows'].dual_units(d['range_half_width']) for d in self.data]
        units += [d['anchor_value_error'].clamp_min(1e-8) for d in self.data[:-1]]
        units += [self.root_support.units()]
        columns, beta_columns, eta_columns = [], [], []
        for i, (gc, rc, mc, glc, mlc) in enumerate(self.coefficients):
            factor = self.absolute_links[i].adjoint(units[-1] if i == 0 else units[i - 1])
            if i:
                factor = factor + self.absolute_links[i].adjoint(units[2 * count + i - 1])
            eta_columns.append(
                (self.data[i]['eta_m'].abs() * units[count + i][:, None, :]).sum(-1)
            )
            beta_columns.append(
                self.beta[i]['coefficient'].abs()
                * factor.expand(self.rows, -1).gather(-1, self.beta[i]['loc'])
            )
            columns.append(
                (
                    glc.abs() * factor[..., None] + mlc.abs() * units[count + i][..., None],
                    rc.abs() * units[i][..., None]
                    + mc.abs() * units[count + i][..., None]
                    + gc.abs() * factor[..., None],
                )
            )
        primal = 0.9 * balance / self.pack(columns, eta_columns, beta_columns).clamp_min(1e-12)
        dual = [s * u for s, u in zip(dual, units)]
        # The dual steps of the rows of the form as their sets need them (a matrix dual: one
        # step per row, optimize.rows.MatrixRows.dual_steps).
        for i, d in enumerate(self.data):
            dual[count + i] = d['rows'].dual_steps(dual[count + i], rows_m[i], balance)
        return primal, dual

    def prox(self, target, metric):
        """Proximal step `argmin_x P(x) + sum_j (x_j - target_j)^2 / (2 metric_j)`, [rows, size].

        P clamps gamma, eta and beta at zero and is, per sector,
        `sum (|e| + half_width |Omega|)^2 / (2 lambda) + sector_value_error |Omega|`, lambda >= 0:
        a soft threshold of Omega, then `sector_prox` on the unscaled multipliers.
        """
        out = target.clone()
        for sl in self.eta_layout + self.beta_layout:
            out[:, sl].clamp_min_(0)
        for i, d in enumerate(self.data):
            lam, e, Omega, gl, gu = self.unpack(out, i)
            if not d['sector_Z_tilde'].shape[-1]:
                gl.clamp_min_(0)
                gu.clamp_min_(0)
                continue
            tl, te, to, _, _ = self.unpack(metric, i)
            physical_Omega = Omega * d['Omega_scale']
            Omega_metric = to * d['Omega_scale'].square()
            # The penalty is even and nondecreasing in |Omega|, so the term
            # sector_value_error * |Omega| can be applied first, as a soft
            # threshold of the target.
            physical_Omega = physical_Omega.sign() * (
                physical_Omega.abs() - Omega_metric * d['sector_value_error']
            ).clamp_min(0)
            args = (
                lam * d['Lambda_scale'],
                e * d['e_scale'],
                physical_Omega,
                d['sector_half_width'],
                tl * d['Lambda_scale'].square(),
                te * d['e_scale'].square(),
                Omega_metric,
            )
            if target.is_cuda:
                from ..cuda_kernels import featurewise_sector_prox

                new_lam, new_e, new_Omega = featurewise_sector_prox(*args)
            else:
                new_lam, new_e, new_Omega = sector_prox(*args, torch.ones_like(e))
            lam.copy_(new_lam / d['Lambda_scale'])
            e.copy_(new_e / d['e_scale'])
            Omega.copy_(new_Omega / d['Omega_scale'])
            gl.clamp_min_(0)
            gu.clamp_min_(0)
        return out

    def dual_step(self, y, features, metric):
        """One step of y: `y + metric * features` projected onto the set of each block.

        The projections are in the metric: boxes of half width `range_half_width` (allocation
        rows) and `anchor_value_error` (anchor rows), `rows.project` for the
        rows of the form, and the L2 ball or box of the input radius for the input rows.
        """
        count = len(self.data)
        out = [
            (y[i] + metric[i] * features[i]).clamp(-d['range_half_width'], d['range_half_width'])
            for i, d in enumerate(self.data)
        ]
        for i in range(count):
            v, sigma = y[count + i] + metric[count + i] * features[count + i], metric[count + i]
            out.append(self.data[i]['rows'].project(v, sigma))
        for i, d in enumerate(self.data[:-1]):
            j = 2 * count + i
            out.append(
                (y[j] + metric[j] * features[j]).clamp(
                    -d['anchor_value_error'], d['anchor_value_error']
                )
            )
        v = y[-1] + metric[-1] * features[-1]
        out.append(self.root_support.project(v))
        return out

    def decode(self, x):
        """Return the unscaled multipliers of x, {layer name: LayerMultipliers}, leading shape.

        The range pair takes what `K` leaves of the coefficient: positive part lower, negative
        part upper.
        """
        states = {}
        features = self.K(x)
        for i, (layer, d) in enumerate(zip(self.problem.layers, self.data)):
            lam, e, Omega, gl, gu = self.unpack(x, i)
            residual = -features[i]
            lower = torch.cat((gl * d['Gamma_lower_scale'], residual.clamp_min(0)[..., None]), -1)
            upper = torch.cat(
                (gu * d['Gamma_upper_scale'], (-residual).clamp_min(0)[..., None]), -1
            )

            def shape(value):
                return value.reshape(*self.leading, *value.shape[1:]).detach()

            states[layer.name] = LayerMultipliers(
                shape(lower),
                shape(upper),
                Lambda=(shape(lam * d['Lambda_scale']) if e.shape[-1] else None),
                e=shape(e * d['e_scale']) if e.shape[-1] else None,
                Omega=shape(Omega * d['Omega_scale']) if e.shape[-1] else None,
            )
            if self.beta[i]['loc'].shape[-1]:
                states[layer.name].split_beta = shape(
                    x[:, self.beta_layout[i]] * self.beta[i]['scale']
                )
            if d['eta_scale'].shape[-1]:
                states[layer.name].eta = shape(x[:, self.eta_layout[i]] * d['eta_scale'])
        return states


@dataclass
class SplitBoundResult:
    """Result of `SplitBoundSession.result`.

    `lower` [*leading] is the objective at the best iterate; it steers the decisions between
    phases, while the reported bound is the library's backward pass. `states` are its
    multipliers with the dual variables of the iterations (to continue from later).
    """

    lower: torch.Tensor
    states: dict
    iterations: int
    seconds: float


class SplitBoundSession:
    """A run of the iterations on one problem, in float32.

    The iterate `z` is x and all dual blocks joined, [rows, size + dual size]. `advance(n)`
    iterates and keeps the best x (`bestx`, bound `best`); `result()` evaluates it. The
    intercepts, the ellipsoids and the balance can be changed in between, keeping the iterate.
    The constraints are taken as valid; they are checked where they are built
    (constraints/layer.py).
    """

    @torch.no_grad()
    def __init__(
        self,
        problem,
        coefficient,
        states=None,
        *,
        balance=10.0,
        history=5,
        block=20,
        use_cuda_graph=True,
        acceleration_interval=None,
        warm_duals=True,
    ):
        """Set up step sizes, starting duals and, on CUDA, the captured block of iterations.

        Args:
            problem: problem.SDPProblem.
            coefficient: [*leading, outputs].
            states: optional {layer name: multipliers} to start from.
            balance: primal/dual balance of the step sizes (`SplitBoundProblem.steps`).
            history: blocks combined by the Anderson acceleration (0 turns it off).
            block: iterations per block (one replay of the CUDA graph).
            use_cuda_graph: capture a block of iterations as a CUDA graph.
            acceleration_interval: blocks between extrapolations (default `history`).
            warm_duals: start the dual variables from the ones in `states`.
        """
        if block < 1 or history < 0 or not math.isfinite(balance) or balance <= 0:
            raise ValueError('Invalid split-SDP settings.')
        self.started = time.monotonic()
        self.balance = float(balance)
        self.history, self.block = history, block
        self.acceleration_interval = (
            max(1, history) if acceleration_interval is None else acceleration_interval
        )
        if self.acceleration_interval < 1:
            raise ValueError('Acceleration interval must be positive.')
        problem, coefficient, states = cast_problem(
            problem, coefficient, states or {}, torch.float32
        )
        self.split = split = SplitBoundProblem(problem, coefficient, states)
        # Step sizes.
        self.T, self.sigma = split.steps(balance)
        self.gamma_blocks = GammaBlockMetric(split, self.T, self.sigma)
        x = split.initial.clone()
        features = split.K(x)
        y = self._smoothed_duals(features)
        self.warm_duals = warm_duals
        self.dual_warm_started = False
        first = states.get(problem.layers[0].name)
        if warm_duals and first is not None and first.split_root_dual is not None:
            y = self._stored_duals(y, states, features)
            self.dual_warm_started = True
        # The iterate and the metric in which its changes are measured.
        self.sizes, self.dim = [v.shape[-1] for v in y], x.shape[-1]
        self.z = torch.cat([x] + y, -1)
        self.metric = torch.cat([self.T] + self.sigma, -1).rsqrt()
        self.graph = None
        if coefficient.is_cuda and use_cuda_graph:
            graph_state = [self.z]
            graph_state.extend(self.gamma_blocks.mutable_state())
            backup = [v.clone() for v in graph_state]
            self.graph = self._capture(self._iteration, graph_state, backup, block, x.device)
        # Best x so far: the given start or, where that is better, the CROWN
        # start (given multipliers can be poor for a changed problem).
        self.bestx = self.split.initial.clone()
        self.best = self.split.objective(self.bestx)
        cold = SplitBoundProblem(problem, coefficient).initial
        value = self.split.objective(cold)
        improve = value > self.best
        self.bestx[improve] = cold[improve]
        self.best = torch.maximum(value, self.best)
        self.average = x.clone()
        self.hist_f, self.hist_r = [], []
        self.step = self.count = 0

    def _smoothed_duals(self, features):
        """Return the default starting duals at the x whose `K x` is `features`.

        Each block gets a smoothed version of the maximizer of `<y, K x - k>` over its set.
        """
        split = self.split
        n = len(split.data)
        y = [torch.zeros_like(v) for v in features]
        for i, d in enumerate(split.data):
            smooth = 0.001 / (
                d['range_half_width'].clamp_min(0.001) * d['range_half_width'].shape[-1]
            )
            y[i] = (
                d['range_half_width']
                * features[i]
                / (features[i].square() + smooth.square()).sqrt()
            )
            y[n + i] = d['rows'].start(features[n + i])
        y[-1] = split.root_support.support_point(features[-1])
        return y

    def _stored_duals(self, y, states, features):
        """Return `y` with the duals stored in `states` in place, projected onto their sets.

        A matrix dual is not stored (its size is that of the input squared,
        optimize.rows.MatrixRows); it keeps its entry of `y`.
        """
        split = self.split
        layers = split.problem.layers
        n = len(layers)
        for i, layer in enumerate(layers):
            state = states.get(layer.name)
            stored = split.data[i]['rows'].stores_dual
            if state is None or state.allocation_dual is None or (
                    state.geometry_dual is None and stored):
                raise ValueError('Incomplete split-PDHG auxiliary dual warm start.')
            y[i] = split.expand(state.allocation_dual, 1).clone()
            if stored:
                y[n + i] = split.expand(state.geometry_dual, 1).clone()
            if i < n - 1:
                if state.split_anchor_dual is None:
                    raise ValueError('Missing split-PDHG anchor dual warm start.')
                y[2 * n + i] = split.expand(state.split_anchor_dual, 1).clone()
        y[-1] = split.expand(states[layers[0].name].split_root_dual, 1).clone()
        if any(a.shape != b.shape or not torch.isfinite(a).all() for a, b in zip(y, features)):
            raise ValueError('Invalid split-PDHG auxiliary dual warm start.')
        # The sets may have shrunk since the duals were stored (tighter ranges). The duals only
        # steer the search; the bound does not depend on them.
        return split.dual_step(y, [torch.zeros_like(v) for v in features], self.sigma)

    def _capture(self, step, graph_state, backup, block, device):
        """Capture `block` calls of `step` as a CUDA graph, then reset `graph_state`.

        As `torch.cuda.graph`, but its (slow) garbage collection and cache release run only
        when less than a quarter of the device memory is free, or before one retry after running
        out of memory.
        """
        for attempt in range(2):
            free, total = torch.cuda.mem_get_info(device)
            if attempt or free < 0.25 * total:
                import gc

                gc.collect()
                torch.cuda.empty_cache()
            try:
                return self._capture_once(step, graph_state, backup, block, device)
            except torch.OutOfMemoryError:
                for value, saved in zip(graph_state, backup):
                    value.copy_(saved)
                if attempt:
                    raise

    def _capture_once(self, step, graph_state, backup, block, device):
        """Two warm-up calls of `step` on a side stream, then the capture."""
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream(device).wait_stream(stream)
        for value, saved in zip(graph_state, backup):
            value.copy_(saved)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(device)
        failure = None
        with torch.cuda.stream(_capture_stream(device)):
            graph.capture_begin(capture_error_mode='global')
            try:
                for _ in range(block):
                    step()
            except BaseException as exc:
                failure = exc
            try:
                graph.capture_end()
            except BaseException as exc:
                # Ending an aborted capture can fail too; report the cause.
                failure = failure or exc
        if failure is not None:
            raise failure
        for value, saved in zip(graph_state, backup):
            value.copy_(saved)
        return graph

    def _unpack(self, value):
        """Split an iterate [rows, size + dual size] into x and the list of dual blocks."""
        return value[:, : self.dim], list(value[:, self.dim :].split(self.sizes, -1))

    def _iteration(self):
        """Run one iteration in place on `z`.

        x+ = prox(x + T (linear - K^T y)),  y+ = proj(y + Sigma K (2 x+ - x)).
        """
        xx, yy = self._unpack(self.z)
        gradient = self.split.linear - self.split.KT(yy)
        new = self.split.prox(xx + self.T * gradient, self.T)
        new = self.gamma_blocks.update(xx, gradient, new, self.T)
        yn = self.split.dual_step(yy, self.split.K(2 * new - xx), self.sigma)
        self.z.copy_(torch.cat([new] + yn, -1))

    def _weighted_residual(self, delta):
        """Measure a change of the iterate in the metric of the iteration (delta / sqrt(step))."""
        return self.gamma_blocks.residual(delta, self.metric, self.T, self.dim)

    def _block(self, taken):
        """Run `taken` iterations; a full block replays the CUDA graph."""
        if self.graph is not None and taken == self.block:
            self.graph.replay()
        else:
            for _ in range(taken):
                self._iteration()

    @torch.no_grad()
    def advance(
        self,
        iterations,
        *,
        check_every=100,
        max_time=float('inf'),
        return_result=True,
        stop_when=None,
    ):
        """Make `iterations` iterations, in blocks of `block`.

        After a block: every `acceleration_interval` blocks (once `history` are stored) an
        Anderson extrapolation `sum_k a_k F(z_k)`, with the weights (sum 1) that minimize
        `|sum_k a_k r_k|`, is kept if one more block from it has a residual below 0.99 of the
        current one and no weight exceeds 100; then the running average of x is updated, and every
        `check_every` iterations the current x and the average are evaluated (`_select`).

        Args:
            iterations: number of iterations.
            check_every: iterations between evaluations of the bound.
            max_time: stop after this many seconds.
            return_result: False skips the final `result()`.
            stop_when: called with the session after each evaluation; True ends the run.
        """
        if iterations < 0 or check_every < 1:
            raise ValueError('Invalid split-SDP iteration settings.')
        started, end = time.monotonic(), self.step + iterations
        z, history = self.z, self.history
        while self.step < end and time.monotonic() - started < max_time:
            before = z.clone()
            taken = min(self.block, end - self.step)
            self._block(taken)
            self.step += taken
            after = z.clone()
            residual = self._weighted_residual(after - before)
            if history:
                self.hist_f.append(after)
                self.hist_r.append(residual)
                if len(self.hist_f) > history:
                    self.hist_f.pop(0)
                    self.hist_r.pop(0)
                interval = self.acceleration_interval
                if len(self.hist_f) == history and self.count % interval == interval - 1:
                    self._extrapolate(taken, residual, after)
            self.count += 1
            self.average += (z[:, : self.dim] - self.average) / (self.count + 1)
            if self.step % check_every < taken or self.step == end:
                self._select()
                if stop_when is not None and self.step < end and stop_when(self):
                    break
        self._select()
        return self.result() if return_result else None

    def _extrapolate(self, taken, residual, after):
        """Try the Anderson extrapolation of the stored blocks; keep it where it helps.

        `after` is the iterate after the last block and `residual` its weighted change; the
        extrapolation runs `taken` iterations and replaces `after` in the rows that pass.
        """
        split, z, history = self.split, self.z, self.history
        R = torch.stack(self.hist_r, 1)
        gram = torch.bmm(R, R.transpose(1, 2)).to(split.initial)
        ridge = torch.finfo(gram.dtype).eps ** 0.5
        reg = ridge * gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30) / history
        gram += reg[:, None, None] * torch.eye(history, device=z.device, dtype=gram.dtype)
        weights = torch.linalg.solve(
            gram, torch.ones(split.rows, history, 1, device=z.device, dtype=gram.dtype)
        ).squeeze(-1)
        weights /= weights.sum(-1, keepdim=True)
        trial = (torch.stack(self.hist_f, 1) * weights.to(z)[..., None]).sum(1)
        # Back into the domain: nonnegative multipliers (lambda just above zero, where the
        # sector penalty is finite) and duals in their sets.
        xx, yy = self._unpack(trial)
        for i in range(len(split.data)):
            lam, _, _, gl, gu = split.unpack(xx, i)
            lam.clamp_min_(1e-18)
            gl.clamp_min_(0)
            gu.clamp_min_(0)
        for sl in split.eta_layout + split.beta_layout:
            xx[:, sl].clamp_min_(0)
        yy = split.dual_step(yy, [torch.zeros_like(v) for v in yy], self.sigma)
        trial = torch.cat([xx] + yy, -1)
        z.copy_(trial)
        self._block(taken)
        norm = self._weighted_residual(z - trial).square().sum(-1)
        good = (
            torch.isfinite(norm)
            & (norm < 0.99 * residual.square().sum(-1))
            & (weights.abs().amax(-1) < 100)
        )
        z.copy_(torch.where(good[:, None], z, after))

    def _select(self):
        """Evaluate the bound of the current x and of the running average; keep the best."""
        for candidate in (self.z[:, : self.dim], self.average):
            candidate = candidate.to(self.split.initial)
            value = self.split.objective(candidate)
            improve = torch.isfinite(value) & (value > self.best)
            self.bestx.copy_(torch.where(improve[:, None], candidate, self.bestx))
            self.best = torch.where(improve, value, self.best)

    @torch.no_grad()
    def set_balance(self, balance):
        """Change the balance: multiply T and divide Sigma by the ratio (their product stays).

        In place, since a captured CUDA graph refers to the tensors; the iterate is kept and the
        Anderson history cleared.
        """
        if not math.isfinite(balance) or balance <= 0:
            raise ValueError('Split balance must be positive and finite.')
        if balance == self.balance:
            return
        ratio = balance / self.balance
        self.T.mul_(ratio)
        for sigma in self.sigma:
            sigma.div_(ratio)
        self.metric.copy_(torch.cat([self.T] + self.sigma, -1).rsqrt())
        self.balance = float(balance)
        for value in self.gamma_blocks.warm:
            value.zero_()
        self.hist_f.clear()
        self.hist_r.clear()

    @torch.no_grad()
    def refresh_geometry(self, d, *, require_improvement=True, rescale_eta=False):
        """Replace the ellipsoids of some layers and continue from the current x.

        The semi-axes enter K and the scales, so a new session is built from the current multipliers
        and dual variables and takes the place of this one.

        Args:
            d: {layer name: [*leading, k, n]}, all k ellipsoids of the layer.
            require_improvement: keep the old ellipsoids if the bound of the current multipliers
                gets worse for any problem.
            rescale_eta: scale eta of the extra ellipsoids by the largest (new / old semi-axis)^2,
                rounded up, so that they cover the same m.

        Returns:
            True if the ellipsoids were replaced.
        """
        if not d:
            return False
        # The bound before the change is only needed to test for improvement.
        before = self.result() if require_improvement else None
        warm_states = {
            name: state.clone()
            for name, state in (before.states if before is not None else self._states()).items()
        }
        layers = []
        for layer in self.split.problem.layers:
            if layer.name not in d:
                layers.append(layer)
                continue
            new_d = d[layer.name].to(layer.domain.d)
            if rescale_eta:
                state = warm_states[layer.name]
                if state.eta is not None:
                    layer.form.rescale_free(state.eta, layer.domain.d, new_d)
            layers.append(layer.with_ellipsoids(new_d))
        problem = replace(self.split.problem, layers=tuple(layers))
        fresh = SplitBoundSession(
            problem,
            self.split.coefficient,
            warm_states,
            balance=self.balance,
            history=self.history,
            block=self.block,
            use_cuda_graph=self.graph is not None,
            acceleration_interval=self.acceleration_interval,
            warm_duals=self.warm_duals,
        )
        if require_improvement:
            after = fresh.result().lower
            change = after - before.lower
            fresh.geometry_embedding_change = dict(
                minimum=float(change.min()), maximum=float(change.max())
            )
            if bool((after < before.lower).any()):
                return False
        else:
            fresh.geometry_embedding_change = None
        # The sets of the dual variables do not depend on the ellipsoids:
        # carry the dual variables over unchanged.
        _, previous_duals = self._unpack(self.z)
        new_primal, _ = fresh._unpack(fresh.z)
        fresh.z.copy_(torch.cat([new_primal] + [v.to(new_primal) for v in previous_duals], -1))
        fresh.step = self.step
        fresh.started = self.started
        self.__dict__.update(fresh.__dict__)
        return True

    @torch.no_grad()
    def refresh_intercepts(self, bounds):
        """Replace the intercepts of the quadratic bounds (including the range), in place.

        K, the scales and the step sizes stay; the linear objective and the boxes of the allocation
        duals change. The iterate is kept (duals projected) and the Anderson history cleared.

        Args:
            bounds: {layer name: theorem.general.QuadraticBounds, or the pair
                (Q_lower, Q_upper)}, [*leading, n, q].
        """
        model = self.split
        layers = []
        for layer, d in zip(model.problem.layers, model.data):
            new = bounds[layer.name]
            # The new quadratic bounds, or only their intercepts.
            values = (new.Q_lower, new.Q_upper) if hasattr(new, 'Q_lower') else new
            ql, qu = (model.expand(q.to(model.initial), 2) for q in values)
            d['Q_lower'].copy_(ql)
            d['Q_upper'].copy_(qu)
            d['range_mid_relative'].copy_(0.5 * (ql[..., -1] + qu[..., -1]))
            d['range_mid'].copy_(d['anchor_value'] + d['range_mid_relative'])
            d['range_half_width'].copy_(0.5 * (qu[..., -1] - ql[..., -1]))
            anchor = model.expand(layer.constraints.quadratic_bounds.anchor, 2)
            for side in ('lower', 'upper'):
                d[f'{side}_value_at_center'].copy_(model._quadratic_at_center(d, side, anchor)[1])
            # The stored problem gets the new intercepts as well.
            shape = (*model.leading, *ql.shape[1:])
            layers.append(
                layer.with_quadratic_bounds(layer.constraints.quadratic_bounds._replace(
                    Q_lower=ql.reshape(shape), Q_upper=qu.reshape(shape)))
            )
        model.problem = replace(model.problem, layers=tuple(layers))
        model.rebuild_linear()
        xx, yy = self._unpack(self.z)
        yy = self.split.dual_step(yy, [torch.zeros_like(v) for v in yy], self.sigma)
        self.z.copy_(torch.cat([xx] + yy, -1))
        self.hist_f.clear()
        self.hist_r.clear()
        self.best = self.split.objective(self.bestx)
        self._select()

    @torch.no_grad()
    def _states(self):
        """Return the multipliers of the best x, with the current dual variables attached.

        The duals only let a later session start from them; they are not part of the bound.
        """
        if bool(self.gamma_blocks.failures > 0):
            raise RuntimeError(
                'Gamma block proximal solve failed tolerance '
                f'{int(self.gamma_blocks.failures)} times.'
            )
        states = self.split.decode(self.bestx)
        _, duals = self._unpack(self.z)
        count = len(self.split.problem.layers)

        def physical(value):
            return value.reshape(*self.split.leading, value.shape[-1]).detach().clone()

        for i, layer in enumerate(self.split.problem.layers):
            state = states[layer.name]
            state.allocation_dual = physical(duals[i])
            if self.split.data[i]['rows'].stores_dual:
                state.geometry_dual = physical(duals[count + i])
            if i < count - 1:
                state.split_anchor_dual = physical(duals[2 * count + i])
        states[self.split.problem.layers[0].name].split_root_dual = physical(duals[-1])
        return states

    @torch.no_grad()
    def result(self):
        """Return the best x as a `SplitBoundResult`: its multipliers and its objective."""
        return SplitBoundResult(
            self.best.reshape(self.split.leading).clone(),
            self._states(),
            self.step,
            time.monotonic() - self.started,
        )


def select_problem_specs(problem, coefficient, indices):
    """Restrict the problem and coefficient to the rows `indices` of the first axis."""
    leading = coefficient.shape[:-1]

    def select(value, tail):
        if value is None:
            return None
        value = torch.as_tensor(value, device=coefficient.device, dtype=coefficient.dtype)
        shape = value.shape[-tail:] if tail else ()
        return torch.broadcast_to(value, (*leading, *shape)).index_select(0, indices).clone()

    layers = []
    for layer in problem.layers:
        quadratic_bounds = layer.constraints.quadratic_bounds
        sectors = layer.constraints.sectors
        domain = layer.domain
        layers.append(
            replace(
                layer,
                constraints=replace(
                    layer.constraints,
                    quadratic_bounds=type(quadratic_bounds)(
                        *(select(value, 2) for value in quadratic_bounds)),
                    sectors=None if sectors is None else type(sectors)(
                        *(select(value, 2) for value in sectors)),
                ),
                domain=LayerDomain(select(domain.zhat, 1), select(domain.d, 2)),
            )
        )
    return replace(
        problem,
        layers=tuple(layers),
        output_bias=select(problem.output_bias, 0),
    ), coefficient.index_select(0, indices)


def _split_balance_forecast(initial, early, candidate, iterations, horizon):
    """Forecast the bound after `horizon` iterations from a trial run.

    `candidate` plus the progress of the second half of the trial, scaled by the share of the
    horizon still ahead. The progress counts at most the gain over the starting bound: losing the
    bound and recovering it is no progress.
    """
    progress = torch.minimum((candidate - early).clamp_min(0), (candidate - initial).clamp_min(0))
    return candidate + max(0.0, 1 - iterations / max(horizon, 1)) * progress


@torch.no_grad()
def choose_split_balance(
    problem,
    coefficient,
    *,
    iterations=200,
    samples=8,
    horizon=2000,
):
    """Choose the primal/dual balance by short trial runs (a heuristic: speed, not validity).

    The first guess `scale` equates the sizes of the starting x and of the dual sets in the
    metric of the step sizes. 0.1, 1 and 10 times it each run `iterations` iterations on up to
    `samples` evenly spaced problems; the best forecast (`_split_balance_forecast`) wins.

    Args:
        problem: problem.SDPProblem.
        coefficient: Objective coefficient, [*leading, outputs].
        iterations: Iterations of each trial run.
        samples: Largest number of problems (rows of the first axis) the trials run on.
        horizon: Iterations the chosen balance is expected to run, for the forecast.

    Returns:
        The balance, and a record of the trials.
    """
    started = time.monotonic()
    ids = (
        torch.linspace(
            0,
            coefficient.shape[0] - 1,
            min(samples, coefficient.shape[0]),
            device=coefficient.device,
        )
        .round()
        .long()
        .unique()
    )
    problem, coefficient = select_problem_specs(problem, coefficient, ids)
    probe_problem, probe_coefficient, _ = cast_problem(problem, coefficient, {}, torch.float32)
    probe = SplitBoundProblem(probe_problem, probe_coefficient)
    t, sigma = probe.steps(1.0)
    primal = (probe.initial.square() / t).sum(-1)
    dual = sum((d['range_half_width'].square() / s).sum(-1) for d, s in zip(probe.data, sigma))
    n = len(probe.data)
    dual += sum(((0.5 / s.shape[-1]) ** 2 / s).sum(-1) for s in sigma[n : 2 * n])
    dual += probe.root_support.metric_radius_squared(sigma[-1])
    dual += sum(
        (d['anchor_value_error'].square() / s).sum(-1)
        for d, s in zip(probe.data[:-1], sigma[2 * n : -1])
    )
    scale = float((primal / dual.clamp_min(1e-30)).sqrt().median().clamp(0.01, 1e4))
    initial = probe.objective(probe.initial)
    # Gains are compared relative to the size of the non-constant part of the bound.
    normalization = (initial - probe.constant).abs().clamp_min(1e-4)
    records = []
    for factor in (0.1, 1.0, 10.0):
        balance = scale * factor
        session = SplitBoundSession(
            problem,
            coefficient,
            balance=balance,
            acceleration_interval=1,
        )

        def attained():
            live = session.split.objective(session.z[:, : session.dim].to(session.split.initial))
            average = session.split.objective(session.average.to(session.split.initial))
            return torch.maximum(live, average)

        session.advance(iterations // 2, return_result=False)
        early = attained()
        session.advance(iterations - iterations // 2, return_result=False)
        # Where the trial has not beaten the starting bound, its current
        # value still tells the trials apart.
        candidate = attained()
        improved = session.best > initial + 1e-10
        candidate = torch.where(improved, session.best, candidate)
        forecast = _split_balance_forecast(initial, early, candidate, iterations, horizon)
        score = float(((forecast - initial) / normalization).mean())
        records.append(
            dict(
                balance=balance,
                score=score,
                attained_score=float(((candidate - initial) / normalization).mean()),
            )
        )
        del session
    selected = max(records, key=lambda row: row['score'])
    return selected['balance'], dict(
        scale=scale,
        selected=selected['balance'],
        trials=records,
        samples=len(ids),
        iterations=iterations,
        seconds=time.monotonic() - started,
    )
