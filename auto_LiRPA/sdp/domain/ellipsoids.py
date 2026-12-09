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
"""Ellipsoids containing the preactivations of each activation layer.

Each layer has a centre zhat and ellipsoids sum_i (z_i - zhat_i)^2 / d_i^2 <= 1. Each ellipsoid is
scaled, with every scale rounded up, to contain the generator set z = c + R u + B v
(||u|| <= 1, ||v||_inf <= 1) given by dynamic forward bound propagation. `propagate` builds the
first ellipsoid of every layer; `ellipsoids_from_m` and `update_ellipsoids` add ellipsoids during a
solve.
"""

from __future__ import annotations

import math
import torch
from torch import Tensor
from dataclasses import dataclass
from contextlib import contextmanager
from functools import wraps
import time
from typing import NamedTuple


def _upper_cast(value, like):
    """Cast `value` to the device and dtype of `like`, rounding positive entries up."""
    result = torch.as_tensor(value, device=like.device, dtype=like.dtype)
    return torch.where(
        result > 0, torch.nextafter(result, torch.full_like(result, torch.inf)), result
    )


# ----------------------------------------------------------------------
# Weights of the scale bound of a generator set
# ----------------------------------------------------------------------
def _on_host(matrix, max_size=200):
    """Return whether an eigenvalue problem is solved on the CPU.

    True for float64 matrices on a GPU up to `max_size`, for which the CPU is faster.
    """
    return matrix.is_cuda and matrix.dtype == torch.float64 and matrix.shape[-1] <= max_size


def symmetric_eigvalsh(matrix):
    """Return the eigenvalues `[..., n]`, ascending, of symmetric matrices `[..., n, n]`."""
    if _on_host(matrix):
        return torch.linalg.eigvalsh(matrix.cpu()).to(matrix.device)
    return torch.linalg.eigvalsh(matrix)


def symmetric_eigh(matrix):
    """Return eigenvalues (ascending, `[..., n]`) and eigenvectors (columns) of matrices."""
    if _on_host(matrix):
        values, vectors = torch.linalg.eigh(matrix.cpu())
        return values.to(matrix.device), vectors.to(matrix.device)
    return torch.linalg.eigh(matrix)


def psd_eigvalsh(matrix):
    """Return eigenvalues of symmetric matrices; zeros for an all-zero matrix (CUDA gives NaN)."""
    zero = matrix.abs().amax(dim=(-2, -1)) == 0
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    safe = torch.where(zero[..., None, None], eye, matrix)
    values = symmetric_eigvalsh(safe)
    return torch.where(zero[..., None], torch.zeros_like(values), values)


def optimize_joint_weights(A, B, steps, initial_weights=None):
    """Optimize weights `p` for the bound of `max ||A u + B v||_2` over a ball and a box.

    For `||u||_2 <= 1`, `||v||_inf <= 1`, `D = diag(p_1, ..., p_m)` and any `p > 0`,

        ||A u + B v||_2^2  <=  sum(p) lambda_max(M(p)),   M(p) = A A^T / p_0 + B D^-1 B^T.  (*)

    The start is the best of three diagonal bounds of `B^T B`; Adam steps then lower a smooth
    maximum of the eigenvalues.

    Args:
        A: `[K, n, r]`, multiplying the ball.
        B: `[K, n, m]`, multiplying the box.
        steps: Number of Adam steps.
        initial_weights: Weights `[K', 1 + m]` of an earlier call, used where they are better.

    Returns:
        `(initial, best, initial_score, best_score, warm_count)`: weights `[K, 1 + m]`
        summing to 1, their `lambda_max(M(p))` `[K]`, and how many started from
        `initial_weights`.
    """
    device = A.device
    # A A^T and B B^T, [K, n, n].
    root_cov = A @ A.transpose(-1, -2)
    box_cov = B @ B.transpose(-1, -2)
    # 1. Starting point: three tau [K, m] with diag(tau) - B^T B positive semidefinite (two
    #    row sums of matrices that dominate |B^T B|, and lambda_max(B B^T)); the smallest
    #    sum per problem is taken. Then ||B v||_2^2 <= sum(tau).
    tau_row = (B.abs() * B.abs().sum(-1, keepdim=True)).sum(-2)
    tau_spec = psd_eigvalsh(box_cov)[..., -1, None].clamp_min(0).expand_as(tau_row)
    candidates = [tau_row, tau_spec]
    if B.shape[-1] <= 1024:
        candidates.append((B.transpose(-1, -2) @ B).abs().sum(-1))
    candidates = torch.stack(candidates, 1)
    which = candidates.sum(-1).argmin(-1)
    tau = candidates[torch.arange(len(B), device=device), which]
    # Weights (a, tau / b) with a = ||A||_2 and b = sqrt(sum(tau)), scaled to sum 1: they
    # give the bound (a + b)^2. The floors guard a zero a or b.
    a = psd_eigvalsh(root_cov)[..., -1].clamp_min(0).sqrt()
    b = tau.sum(-1).clamp_min(0).sqrt()
    initial = torch.cat((a[:, None], tau / b[:, None].clamp_min(1e-30)), dim=-1)
    initial = initial / initial.sum(-1, keepdim=True).clamp_min(1e-30)
    # M(p) divides by the weights, so every weight is at least `floor`.
    floor = 1e-8 / initial.shape[-1]
    initial = initial.clamp_min(floor)
    initial = initial / initial.sum(-1, keepdim=True)

    def matrix(p):
        """Return `M(p)` of (*) for the weights `p` `[K, 1 + m]`, as `[K, n, n]`."""
        return root_cov / p[:, 0, None, None] + (B / p[:, None, 1:]) @ B.transpose(-1, -2)

    # 2. Weights of an earlier call replace the start where their eigenvalue is smaller
    #    (only if B has the same number of columns).
    warm_count = 0
    if initial_weights is not None:
        warm = torch.as_tensor(initial_weights, device=device, dtype=initial.dtype)
        if warm.ndim == 2 and warm.shape[1] == initial.shape[1]:
            count = min(len(warm), len(initial))
            valid = torch.isfinite(warm[:count]).all(-1) & (warm[:count] > 0).all(-1)
            candidate = initial.clone()
            candidate[:count] = torch.where(valid[:, None], warm[:count], candidate[:count])
            candidate = candidate / candidate.sum(-1, keepdim=True)
            improve = (
                psd_eigvalsh(matrix(candidate))[..., -1] < psd_eigvalsh(matrix(initial))[..., -1]
            )
            initial = torch.where(improve[:, None], candidate, initial)
            warm_count = int(improve.sum())
    # 3. Adam on the logits; the extra last pass only evaluates the last step.
    initial_score = psd_eigvalsh(matrix(initial))[..., -1]
    best_score = initial_score.detach().clone()
    best = initial.detach().clone()
    with torch.enable_grad():
        logits = initial.log().detach().requires_grad_(True)
        optimizer = torch.optim.Adam([logits], lr=0.05)
        for step in range(steps + 1):
            # Weights from the logits: positive, at least `floor`, sum 1.
            p = logits.softmax(-1) * (1 - floor * initial.shape[-1]) + floor
            eig = psd_eigvalsh(matrix(p))
            score = eig[..., -1]
            with torch.no_grad():
                improve = torch.isfinite(score) & (score < best_score)
                best_score = torch.where(improve, score, best_score)
                best = torch.where(improve[:, None], p.detach(), best)
            if step == steps:
                break
            # Loss: the smooth maximum temperature * logsumexp(eig / temperature) over the
            # starting value; the temperature falls from 2% to 0.2% of the starting value.
            temperature = initial_score.detach().clamp_min(1e-20) * (
                0.02 * (0.1 ** (step / max(1, steps - 1)))
            )
            loss = (
                temperature
                * torch.logsumexp(eig / temperature[:, None], dim=-1)
                / initial_score.detach().clamp_min(1e-20)
            ).sum()
            if not bool(torch.isfinite(loss)):
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return initial, best, initial_score, best_score, warm_count


# ----------------------------------------------------------------------
# Generator sets and the ellipsoids that contain them
# ----------------------------------------------------------------------
@dataclass
class GeneratorState:
    """The generator set `center + root u + box v + e` of one node and batch element.

    `||u|| <= 1` in the norm of the input set (`norm` 2 or `inf`), `||v||_inf <= 1` and
    `|e_i| <= error_i`; `error` covers rounding and dropped generators. `center` and
    `error` are `[n]`, `root` `[n, r]` and `box` `[n, m]` (one column per relaxed
    neuron).
    """

    center: torch.Tensor
    root: torch.Tensor
    box: torch.Tensor
    error: torch.Tensor
    norm: float


@contextmanager
def ieee_matmul():
    """Switch TF32 off for CUDA matrix products in the block: the error bounds assume IEEE."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def ieee_call(fn):
    """Decorate `fn` to run inside `ieee_matmul`."""

    @wraps(fn)
    def wrapped(*args, **kwargs):
        """Call `fn` with TF32 switched off."""
        with ieee_matmul():
            return fn(*args, **kwargs)

    return wrapped


# Arithmetic with rounding control: the helpers below return upper bounds of the exact
# result, enlarged by its rounding error bound (`gamma`) and moved one float up (`up`).
def gamma(n, x):
    """Return `gamma_n = n u / (1 - n u)` for the dtype of `x` (`u = eps / 2`), rounded up.

    A floating-point sum or dot product of `n` terms is off by at most `gamma_n` times the
    sum of the absolute values of its terms.
    """
    u = torch.finfo(x.dtype).eps / 2
    return math.nextafter(n * u / (1 - n * u), math.inf)


def without_generators(state):
    """Return whether a generator set is a point up to its error (e.g. all ReLUs in front dead)."""
    return not bool(state.root.ne(0).any()) and not bool(state.box.ne(0).any())


def up(x):
    """Move every entry of `x` to the next larger floating-point number."""
    return torch.nextafter(x, torch.full_like(x, math.inf))


def sum_up(x, dim=-1):
    """Return an upper bound `s / (1 - gamma_n)` of the exact sum of nonnegative entries."""
    return up(x.sum(dim=dim) / (1 - gamma(x.shape[dim], x)))


def norm_up(x, dim=-1):
    """Return an upper bound of the exact Euclidean norm along `dim`."""
    return up(sum_up(up(x.abs().square()), dim).clamp_min(0).sqrt())


def posmm(a, b):
    """Return an entrywise upper bound of the exact product `a @ b` of nonnegative matrices."""
    return up((a @ b) / (1 - gamma(a.shape[-1], a)))


def op_upper(x):
    """Return the upper bound `sqrt(||X||_1 ||X||_inf)` of the spectral norm of `X >= 0`.

    `X` is `[..., n, m]` and the result `[...]`; it also bounds `||Y||_2` for
    `|Y| <= X`.
    """
    return up(up(sum_up(x, -1).amax(-1) * sum_up(x, -2).amax(-1)).clamp_min(0).sqrt())


@ieee_call
def spectral_upper(B):
    """Return a rigorous upper bound `[...]` of the spectral norm of `B` `[..., n, m]`.

    With a computed eigendecomposition `V diag(lambda) V^T` of `H = B B^T`,

        lambda_max(B B^T)  <=  max(lambda_n, 0) (1 + ||orth||_2) + ||residual||_2 + ||he||_2,

    where `he`, `residual` and `orth` bound `|H - B B^T|`, `|H - V diag(lambda) V^T|`
    and `|V^T V - I|` entry by entry, and `op_upper` bounds their norms. Zero for
    `m = 0`.
    """
    if B.shape[-1] == 0:
        return B.new_zeros(B.shape[:-2])
    # 1. H = B B^T as computed, [..., n, n]. Every entry is a dot product of
    #    m terms: |H - B B^T| <= gamma_m |B| |B|^T = he.
    H = B @ B.transpose(-1, -2)
    he = up(gamma(B.shape[-1], B) * posmm(B.abs(), B.abs().transpose(-1, -2)))
    eye = torch.eye(B.shape[-2], device=B.device, dtype=B.dtype)
    # 2. Eigendecomposition of the symmetrized H; an all-zero H gets zero eigenvalues.
    zero = H.abs().amax(dim=(-2, -1)) == 0
    safe = torch.where(zero[..., None, None], eye, (H + H.transpose(-1, -2)) * 0.5)
    eigen, V = symmetric_eigh(safe)
    eigen = torch.where(zero[..., None], torch.zeros_like(eigen), eigen)
    # rec = V diag(lambda) V^T as computed and re its rounding error; residual bounds
    # |H - V diag(lambda) V^T| entry by entry.
    rec = (V * eigen.unsqueeze(-2)) @ V.transpose(-1, -2)
    re = up(
        gamma(B.shape[-2] + 1, B)
        * posmm(V.abs() * eigen.abs().unsqueeze(-2), V.abs().transpose(-1, -2))
    )
    residual = up((H - rec).abs() + re + gamma(2, B) * (H.abs() + rec.abs()))
    # 3. orth bounds |V^T V - I| entry by entry: the computed difference plus rounding.
    orth = up(
        (V.transpose(-1, -2) @ V - eye).abs()
        + gamma(B.shape[-2], B) * posmm(V.abs().transpose(-1, -2), V.abs())
        + gamma(2, B) * 2
    )
    # 4. lambda_max(B B^T) <= lambda_max(V diag(lambda) V^T) + ||residual||
    #    + ||he||, and the first term is at most max(lambda_n, 0) ||V||^2.
    upper = up(
        eigen[..., -1].clamp_min(0) * (1 + op_upper(orth)) + op_upper(residual) + op_upper(he)
    )
    return up(upper.clamp_min(0).sqrt())


@ieee_call
def optimize_generator_scales(state, center, d, *, steps=20, initial_weights=None):
    """Return scales `s_k` for which `E(center, s_k d[k])` contains the generator set.

    Divided by `d[k]`, the set is `A u + B v + e`, and with the weights `p` of
    `optimize_joint_weights`

        s_k  =  sqrt(sum(p)) || [A / sqrt(p_0),  B D^(-1/2)] ||_2  +  || e / d[k] ||_2,

    rounded up at every step.

    Args:
        state: The `GeneratorState`.
        center: Centre of the ellipsoids, `[n]`.
        d: Their positive semi-axes, `[K, n]`.
        steps: Adam steps of `optimize_joint_weights`.
        initial_weights: Weights of an earlier call (`detail['weights']`) to warm-start from.

    Returns:
        `(scales [K], detail)`: `detail['weights']` are the weights used and
        `detail['warm_started_members']` counts the shapes that started from
        `initial_weights`.
    """
    center = center.to(state.center)
    d = d.to(state.center)
    # 1. Every row divided by its axis, once per shape: root [K, n, r], box [K, n, m], and
    #    the offset between the two centres, displacement [K, n].
    root = state.root[None] / d[:, :, None]
    box = state.box[None] / d[:, :, None]
    offset = state.center - center
    displacement = offset[None] / d
    # 2. A multiplies the unit ball, B coefficients in [-1, 1]: the root of a box input set,
    #    the box, and the displacement (coefficient 1).
    A = root if state.norm == 2 else root[:, :, :0]
    B = torch.cat(([box] if state.norm == 2 else [root, box]) + [displacement[:, :, None]], -1)
    # 3. The weights, one row per shape.
    _, best, _, _, warm_count = optimize_joint_weights(A, B, steps, initial_weights)

    # 4. The scale for these weights, every operation rounded up.
    def evaluate(w):
        """Return the scales `[K]` for the weights `w` (one row per shape), rounded up."""
        w = w.to(d)
        # [A / sqrt(p_0), B / sqrt(p_1..m)], [K, n, r + m].
        sqrt0 = w[:, 0, None, None].sqrt()
        sqrtb = w[:, None, 1:].sqrt()
        weighted = torch.cat((A / sqrt0, B / sqrtb), -1)
        # `division` bounds the rounding of the square root and division in every entry;
        # its Frobenius norm bounds the change of the spectral norm.
        division = up(gamma(3, d) * weighted.abs() / (1 - gamma(3, d)))
        # sqrt(sum(p)) * || weighted ||_2
        radius = up(
            up(w.sum(-1) / (1 - gamma(w.shape[-1], w))).sqrt()
            * up(spectral_upper(weighted) + norm_up(division.flatten(1)))
        )
        # Per coordinate, what A and B miss: the state error, the rounding of offset and
        # (normalization) of the divisions in step 1; its norm over the axes is added.
        err = up(state.error + gamma(2, d) * (state.center.abs() + center.abs()))
        normalization = up(
            gamma(2, d)
            * (sum_up(root.abs()) + sum_up(box.abs()) + displacement.abs())
            / (1 - gamma(2, d))
        )
        extra = up(err[None] / d / (1 - gamma(2, d)) + normalization)
        return up(radius + norm_up(extra))

    with torch.no_grad():
        weights = best.detach()
        radius = evaluate(weights)
    return radius, dict(weights=weights, warm_started_members=warm_count)


@torch.no_grad()
def dynamic_forward_forms(net, targets, bounds):
    """Return `(G, c)` of nodes from the library's dynamic forward mode: values are `c + G e`.

    `e` in `[-1, 1]^V` holds the `n_x` input coordinates (scaled by the half widths of the
    input box; an L2 ball is passed as its bounding box) and one variable per relaxed neuron.
    Whatever the traversal changes on the network is restored.

    Args:
        net: The BoundedModule, holding the current input.
        targets: Nodes whose forms are returned; unperturbed ones are skipped.
        bounds: `{node name: (lower, upper)}`, put on the nodes for the call.

    Returns:
        `({node name: (G, c)}, n_x)`, `G` `[batch, elements, variables]` and `c`
        `[batch, elements]`.
    """
    roots = net.roots()
    targets = [node for node in targets if node.perturbed]
    # The library overwrites the bounds of the nodes; those of the call are put back after.
    names = {name for name in bounds if name in net._modules} | {node.name for node in targets}
    saved_bounds = {name: (net[name].lower, net[name].upper) for name in names}
    saved_linear = {node.name: node.linear for node in net.nodes() if hasattr(node, 'linear')}
    saved_dynamic = net.dynamic
    saved_perturbations = {
        root.name: root.perturbation for root in roots
        if getattr(root, 'perturbation', None) is not None
    }
    options = net.bound_opts['dynamic_forward']
    saved_mode = options['generators']
    # The traversal recomputes every relaxation; what the last backward pass left is read
    # later (constraints.layer.crown_line_slopes), so it is put back.
    relaxation = ('lw', 'lb', 'uw', 'ub', '_start')
    saved_relaxation = {
        node.name: {key: vars(node)[key] for key in relaxation if key in vars(node)}
        for node in net.nodes()
    }
    try:
        for name, (lower, upper) in bounds.items():
            if name in net._modules:
                net[name].lower, net[name].upper = lower, upper
        # Prepare the inputs as compute_bounds does for method='dynamic-forward'.
        net.dynamic = True
        # Forward mode: reverse mode would need backward rules for these relaxations.
        options['generators'] = 'forward'
        variables = 0
        for root in roots:
            if root.name in saved_perturbations:
                root.perturbation = _bounding_box(root.perturbation, root.forward_value)
                root.linear, root.center, root.aux = root.perturbation.init(
                    root.forward_value, forward=True
                )
                root.dim = root.linear.lw.shape[1]
                variables += root.dim
        net.init_forward(roots, variables)
        if not targets:
            return {}, variables
        _, _, generators = net.forward_general_dynamic(
            node=targets[0], generators={node.name: None for node in targets})
        return generators, variables
    finally:
        options['generators'] = saved_mode
        net.dynamic = saved_dynamic
        for root in roots:
            if root.name in saved_perturbations:
                root.perturbation = saved_perturbations[root.name]
        for name, (lower, upper) in saved_bounds.items():
            net[name].lower, net[name].upper = lower, upper
        for node in net.nodes():
            if node.name in saved_linear:
                node.linear = saved_linear[node.name]
            elif hasattr(node, 'linear'):
                del node.linear
            for key in relaxation:
                if key in saved_relaxation[node.name]:
                    setattr(node, key, saved_relaxation[node.name][key])
                elif key in vars(node):
                    delattr(node, key)


def _bounding_box(perturbation, x0):
    """Return the input box given to dynamic forward mode: the box itself, or `x0 -+ eps`.

    For an L2 ball `||x - x0||_2 <= eps` the library writes `x = x0 + eps e` with `e` in
    `[-1, 1]`, and the ball is `||e||_2 <= 1`.
    """
    if perturbation.norm not in (2, math.inf):
        raise NotImplementedError('The input set must be an L2 ball or a box.')
    if (perturbation.norm == math.inf and perturbation.x_L is not None
            and perturbation.x_U is not None):
        return perturbation
    eps = torch.as_tensor(perturbation.eps, dtype=x0.dtype, device=x0.device)
    if perturbation.norm == 2:
        batch = x0.shape[0]
        if eps.numel() not in (1, batch):
            raise NotImplementedError('An L2 ball needs one radius per batch element.')
        eps = eps.reshape(-1, *([1] * (x0.ndim - 1)))
    from ...perturbations import PerturbationLpNorm
    return PerturbationLpNorm(norm=math.inf, x_L=x0 - eps, x_U=x0 + eps)


def generator_states(form, root, variables, dtype):
    """Return the generator sets of a node, one per batch element, from `form = (G, c)`.

    Each `GeneratorState` has `G[:, :n_x]` (`n_x = variables`) as `root`,
    `G[:, n_x:]` as `box` and `c` as computed (like a forward pass) as centre; the norm
    comes from the input node `root`. The library does not track rounding, so `error` is a
    guard, not a derived bound: 8 units of rounding times the absolute sum of each row of `G`.
    """
    perturbation = root.perturbation
    if perturbation.norm not in (2, math.inf):
        raise NotImplementedError('The input set must be an L2 ball or a box.')
    generators, centre = form
    batch = centre.shape[0]
    weight = generators.reshape(batch, -1, generators.shape[-1]).to(dtype)  # [batch, n, V]
    center = centre.reshape(batch, -1).to(dtype)
    root_matrix = weight[:, :, :variables]  # [batch, n, n_x]
    box_matrix = weight[:, :, variables:]  # [batch, n, m]
    reach = root_matrix.abs().sum(-1) + box_matrix.abs().sum(-1)
    error = up(8 * torch.finfo(centre.dtype).eps * reach)
    return [
        GeneratorState(
            center[b],
            root_matrix[b].contiguous(),
            box_matrix[b].contiguous(),
            error[b],
            perturbation.norm,
        )
        for b in range(batch)
    ]


class GeneratorGeometry:
    """The generator sets of one call, and ellipsoids that contain them.

    The sets come from one dynamic forward traversal on the intervals `bounds` and are read
    per node by `get`. `refreshed` is a second object on tighter intervals
    (`refreshed_generator`); `warm_weights` `{(node name, batch index): weights}`
    keeps the weights between calls of `update_ellipsoids`.
    """

    def __init__(self, net, bounds, dtype=torch.float64):
        """Prepare the sets of `net` on the intervals `bounds`, in the precision `dtype`."""
        self.net = net
        self.bounds = bounds
        self.dtype = dtype
        self.records = []
        self.refreshed = None
        self.warm_weights = {}
        self.states = {}
        # Limits on the generators of a state and the entries of its matrix (compress).
        self.max_columns = 4096
        self.max_entries = 8_000_000
        self.dropped_columns = 0
        # Whether the traversal has run, and why it gave nothing if it did not.
        self.swept = False
        self.unsupported = None
        self.forms, self.variables = {}, 0
        # Scales computed by enclose, {(node name, batch index): [(state, centre, axes, scale)]}.
        self.export_cache = {}

    def compress(self, s):
        """Limit the number of generators of a state; the rest goes into `error`.

        At most `min(max_columns, max_entries // n)` columns of `root` and `box` stay,
        those with the largest absolute sums. A dropped column `g` moves coordinate `i` by
        at most `|g_i|`, which is added to `error_i`. The state is changed in place.
        """
        # The number of columns that may stay.
        budget = min(self.max_columns, self.max_entries // max(1, len(s.center)))
        nr, nb = s.root.shape[1], s.box.shape[1]
        if nr + nb <= budget:
            return s
        # Keep the `budget` columns of root and box with the largest absolute sums.
        score = torch.cat((sum_up(s.root.abs(), 0), sum_up(s.box.abs(), 0)))
        keep = torch.zeros_like(score, dtype=torch.bool)
        keep[torch.argsort(score, descending=True, stable=True)[:budget]] = True
        # Per coordinate, the most the removed generators can move it.
        removed = up(sum_up(s.root[:, ~keep[:nr]].abs()) + sum_up(s.box[:, ~keep[nr:]].abs()))
        s.error = up(s.error + removed)
        s.root = s.root[:, keep[:nr]]
        s.box = s.box[:, keep[nr:]]
        self.dropped_columns += nr + nb - budget
        return s

    def restricted(self, other):
        """Return the sets `other` as this object shows them: here whole nodes, as they are.

        problem.PatchGenerator restricts them to the patches of a job.
        """
        return other

    def update_bounds(self, bounds):
        """Switch to the intervals `bounds`; every set is computed again."""
        self.bounds = bounds
        self.states = {}
        self.export_cache = {}
        self.swept = False
        self.unsupported = None
        self.forms, self.variables = {}, 0

    def get(self, node):
        """Return the generator sets of `node`, one `GeneratorState` per batch element.

        None if the traversal does not reach the node or it does not depend on the input, if a
        set is not finite, or if dynamic forward mode does not support the graph (the reason is
        in `self.unsupported`). The first call traverses up to the input of every activation.
        """
        if node.name in self.states:
            return self.states[node.name]
        if not self.swept:
            self.swept = True
            self._traverse([activation.inputs[0]
                            for activation in self.net.get_enabled_alpha_activations()])
        if node.name not in self.forms and self.unsupported is None:
            # A node behind the last activation input: traverse up to it.
            self._traverse([node])
        form = self.forms.get(node.name)
        states = None
        if form is not None:
            root = self.net[self.net.root_names[0]]
            states = generator_states(form, root, self.variables, self.dtype)
            if all(
                bool(torch.isfinite(s.center).all() & torch.isfinite(s.error).all()) for s in states
            ):
                states = [self.compress(s) for s in states]
            else:
                states = None
        self.states[node.name] = states
        return states

    def _traverse(self, targets):
        """Add the forms of `targets` and of the nodes in front of them.

        If dynamic forward mode cannot do it, the reason is kept in `self.unsupported`.
        """
        net = self.net
        if any(
            activation.inputs[0].name not in self.bounds
            for activation in net.get_enabled_alpha_activations()
        ):
            self.unsupported = 'an activation input has no interval'
            return
        try:
            forms, self.variables = dynamic_forward_forms(net, targets, self.bounds)
            self.forms.update(forms)
        except NotImplementedError as error:
            # An operator or an input set dynamic forward mode cannot handle.
            self.unsupported = str(error)

    @torch.no_grad()
    @ieee_call
    def row_shape(self, node):
        """Return the centre of the generator set of `node` and the shape of its ellipsoid.

        The shape is the row norm `a_i = sqrt(sum_j R_ij^2 + sum_j B_ij^2) + error_i`, rounded
        up and at least `1e-9` times its largest entry; it contains the set only after
        `enclose`. Both are `[batch, *node shape]` in the dtype of the network.
        """
        states = self.get(node)
        if states is None:
            raise NotImplementedError(
                f'{node.name}: no generator set reaches this node'
                + (f' ({self.unsupported}).' if self.unsupported else '.')
            )
        lower, _ = self.bounds[node.name]
        shape = lower.shape
        center = torch.stack([s.center for s in states]).to(lower).reshape(shape)
        rows = torch.stack(
            [
                up(up(sum_up(up(s.root.square())) + sum_up(up(s.box.square()))).sqrt() + s.error)
                for s in states
            ]
        )
        rows = torch.maximum(rows, rows.amax(1, keepdim=True) * 1e-9)
        return center, _upper_cast(rows, lower).reshape(shape)

    def first_ellipsoid(self, node):
        """Return the ellipsoid a layer starts with, for the input `node` of its activation.

        Centre `c` of the generator set and the shape of `row_shape`, scaled by
        `enclose`. For a first layer with an L2 input ball this is the exact image of the
        ball, `a_i = eps ||W_i||`; any positive shape would be valid. Returns `(center, d)`,
        `[batch, *node shape]`; `d` is zero if no neuron moves.
        """
        center, d = self.row_shape(node)
        if not bool((d > 0).any()):
            return center, d
        (center, d), records = self.enclose(node, center, d, allow_expansion=True)
        self.records.extend(records)
        rejected = [record['reason'] for record in records if not record['accepted']]
        if rejected:
            raise NotImplementedError(
                f'{node.name}: no ellipsoid contains the generator set ({rejected[0]}).'
            )
        return center, d

    @torch.no_grad()
    def point_enclosure(self, node, center):
        """Return ellipsoids around `center` for generator sets without generators.

        Such a set is a point `c` up to its error. With `o_i = |c_i - center_i| + error_i`
        and `m` nonzero `o_i`, the axes `d_i = sqrt(m) o_i` give
        `sum_i (z_i - center_i)^2 / d_i^2 <= 1`; `o_i = 0` gets the fixed axis 0. Returns
        `(d [batch, *node shape], point [batch])`; `d` is valid only where `point`.
        """
        states = self.get(node)
        d = torch.zeros_like(center)
        point = torch.zeros(center.shape[0], dtype=torch.bool, device=center.device)
        if states is None:
            return d, point
        for index, s in enumerate(states):
            if not without_generators(s):
                continue
            offset = (s.center - center[index].reshape(-1).to(s.center)).abs() + s.error
            offset = torch.where(offset > 0, up(offset), offset)
            count = int(offset.ne(0).sum())
            values = offset * math.sqrt(max(count, 1))
            # An axis below the normal float range becomes 0: its m, below
            # 3.4e38 * (1.2e-38)^2 in float32, is far under the rounding allowances, and a
            # tiny positive axis would make the scaled dual variables infinite.
            tiny = torch.finfo(center.dtype).tiny
            values = torch.where(values < tiny, torch.zeros_like(values),
                                 up(up(values).to(center.dtype)).to(values))
            d[index] = values.to(center.dtype).reshape_as(center[index])
            point[index] = True
        return d, point

    @torch.no_grad()
    @ieee_call
    def enclose(
        self,
        node,
        center,
        d,
        *,
        preserve_center=False,
        allow_expansion=False,
    ):
        """Scale the ellipsoid `E(center, d)` to contain the generator set of `node`.

        Per batch element the scale `s` of `optimize_generator_scales` is accepted if
        finite, positive and below `1 - 1e-6` (any size with `allow_expansion`); the element
        then gets the semi-axes `s * d`, rounded up, and the centre of the set unless
        `preserve_center`. Other elements are returned unchanged and are not certified.

        Args:
            node: The node whose generator set is enclosed.
            center: Centre of the ellipsoid, `[batch, *node shape]`.
            d: Its semi-axes, `[batch, *node shape]`.
            preserve_center: Keep `center` instead of the centre of the generator set.
            allow_expansion: Accept scales of 1 and above.

        Returns:
            `((new_center, new_d), records)` with one record dict per batch element (its
            `accepted` flag tells whether it is certified), or `(None, [record])` if the
            node has no generator set.
        """
        started = time.monotonic()
        states = self.get(node)
        if states is None:
            return None, [
                dict(node=node.name, accepted=False, reason='unsupported_or_resource_limit')
            ]
        # Copies of the arguments; accepted batch elements are overwritten below.
        new_center = center.clone()
        new_d = d.clone()
        records = []
        for index, s in enumerate(states):
            # The requested semi-axes of this batch element, [n].
            a = d[index].detach().to(s.center).reshape(-1)
            record = dict(node=node.name, accepted=False, axis_ratio=1.0,
                          dtype=str(s.center.dtype))
            records.append(record)
            # A zero axis cannot be scaled.
            if not bool((a > 0).all()):
                record['reason'] = 'fixed_d'
                continue
            # The centre of the ellipsoid: the one passed in, or the centre of
            # the generator set rounded to the dtype the caller stores.
            installed = (
                center[index].to(s.center).reshape(-1)
                if preserve_center
                else s.center.to(center.dtype).to(s.center)
            )
            radius, record['export_cache_hit'] = self._scale((node.name, index), s, installed, a)
            record.update(
                axis_ratio=float(radius),
                root_columns=s.root.shape[1],
                residual_columns=s.box.shape[1],
                dropped_columns=self.dropped_columns,
            )
            # Accept a finite positive scale below 1 by a margin (any with allow_expansion).
            if not bool(torch.isfinite(radius) & (radius > 0)) or (
                not allow_expansion and bool(radius >= 1 - 1e-6)
            ):
                record['reason'] = 'no_smaller_scale'
                continue
            # The semi-axes s * a, rounded up after the product and again
            # after the cast to the dtype of the caller.
            values = up(up(a * radius).to(d.dtype))
            new_d[index] = values.reshape_as(d[index])
            new_center[index] = installed.to(center.dtype).reshape_as(center[index])
            record.update(accepted=True, reason='generator_enclosure')
        for record in records:
            record['batch_seconds'] = time.monotonic() - started
        return (new_center, new_d), records

    def _scale(self, key, state, center, axes):
        """Return the scale of `E(center, axes)` for `state` and whether it was cached.

        The scale is that of `optimize_generator_scales` without weight steps. A stored
        state never changes, so the same state object, centre and axes give the same scale; up
        to 64 results of the current state are kept per `key`, `(node name, batch index)`.
        """
        entries = self.export_cache.setdefault(key, [])
        for cached_state, cached_center, cached_axes, scale in entries:
            if (cached_state is state and torch.equal(center, cached_center)
                    and torch.equal(axes, cached_axes)):
                return scale, True
        scales, _ = optimize_generator_scales(state, center, axes[None], steps=0)
        entries[:] = [entry for entry in entries if entry[0] is state][-63:]
        entries.append((state, center.clone(), axes.clone(), scales[0].detach().clone()))
        return scales[0], False


# ----------------------------------------------------------------------
# Updating the ellipsoids of a layer during a solve
#
# All members are centred at the layer centre; their semi-axes are [1 or spec, batch, K, n].
# ----------------------------------------------------------------------
def refreshed_generator(net, first, boxes):
    """Return the generator sets on the current intervals `boxes` of the preactivations.

    The sets are kept as `first.refreshed` and recomputed on later calls.

    Args:
        net: The BoundedModule.
        first: The `GeneratorGeometry` of `propagate` (or a patch view of it).
        boxes: `{activation name: (lower, upper)}`, `[batch, n]`, each intersected with the
            interval of `first`.

    Returns:
        `(generator, records)`, one record per interval with its `width_ratio` (new summed
        width over the old one, None without an old interval).
    """
    # 1. The intervals of `first` intersected with the current ones, in a copy.
    bounds = dict(first.bounds)
    records = []
    for name, (lo, hi) in boxes.items():
        # `name` is an activation; the interval belongs to its input node.
        node = net[name].inputs[0]
        old = bounds.get(node.name)
        if old is None:
            # No interval so far: the one of the optimizer, in the shape of the node.
            lo, hi = lo.reshape(node.output_shape), hi.reshape(node.output_shape)
        else:
            # Both intervals hold, so their intersection does.
            lo = torch.maximum(old[0], lo.reshape_as(old[0]).to(old[0]))
            hi = torch.minimum(old[1], hi.reshape_as(old[1]).to(old[1]))
        if bool((lo > hi).any()):
            raise ValueError('Invalid certified geometry-refresh interval.')
        bounds[node.name] = (lo.clone(), hi.clone())
        width = float((old[1] - old[0]).sum()) if old is not None else None
        records.append(
            dict(
                node=node.name,
                width_ratio=(
                    None if width is None else float((hi - lo).sum()) / width if width else 1.0
                ),
            )
        )
    # 2. A second object with the limits of `first` at the first call, new intervals later.
    if first.refreshed is None:
        first.refreshed = GeneratorGeometry(net, bounds, dtype=first.dtype)
        first.refreshed.max_columns = first.max_columns
        first.refreshed.max_entries = first.max_entries
    else:
        first.refreshed.update_bounds(bounds)
    return first.restricted(first.refreshed), records


def d_from_duals(state, center, base_d, starts, weights, device):
    """Propose ellipsoid shapes `d` with a large score `sum_i p_i / d_i^2` (not rigorous).

    The shape `a / sqrt(t)`, scaled by its estimated (unrounded) scale `radius(t)`, has the
    score `sum_i p_i t_i / a_i^2 / radius(t)^2`; twelve Adam steps on `log t` (within 4 of
    the start) increase it.

    Args:
        state: The `GeneratorState` of the layer.
        center: Centre of the ellipsoids, `[n]`.
        base_d: The base shape `a`, `[n]`.
        starts: Starting shapes, `[r, n]`.
        weights: The weights `p`, `[r, n]`.
        device: Device of the computation.

    Returns:
        The shapes `[r, n]`, which `GeneratorGeometry.enclose` must scale.
    """
    dtype = state.center.dtype

    def tensor(x):
        """Return `x` as a tensor in the precision of the state on `device`."""
        return torch.as_tensor(x, dtype=dtype, device=device)

    # 1. The set in units of the base axes: G = root / a [n, r], B = box / a [n, m] and the
    #    error with the offset of the centres [n]; their Gram matrices and absolute row sums.
    a = tensor(base_d).clamp_min(1e-20)
    G = tensor(state.root) / a[:, None]
    B = tensor(state.box) / a[:, None]
    err = tensor(state.error) + (tensor(state.center) - tensor(center)).abs()
    err = err / a
    root_cov = G @ G.T
    box_cov = B @ B.T
    row_g = G.abs().sum(-1)
    row_b = B.abs().sum(-1)

    def spectral(cov, t):
        """Return `||diag(t)^(1/2) M||_2` for `cov = M M^T` and every row of `t`."""
        sq = t.sqrt()
        A = cov[None] * sq[:, :, None] * sq[:, None, :]
        return symmetric_eigvalsh(A).amax(-1).clamp_min(1e-24).sqrt()

    def box(matrix, cov, row, t, gram=True):
        """Return an estimate of `max ||diag(t)^(1/2) M v||_2` over `||v||_inf <= 1`, `[r]`.

        The smallest of `sqrt(sum_i t_i row_i^2)`, `sqrt(m) ||diag(t)^(1/2) M||_2` and
        (with `gram`) `sqrt(sum_jk |(M^T diag(t) M)_jk|)`; `row` are the row sums of
        `|M|`.
        """
        if matrix.shape[-1] == 0:
            return t.sum(-1) * 0
        upper = (t * row.square()).sum(-1).sqrt()
        upper = torch.minimum(upper, math.sqrt(matrix.shape[-1]) * spectral(cov, t))
        if gram:
            K = torch.einsum('in,ri,im->rnm', matrix, t, matrix)
            upper = torch.minimum(upper, K.abs().sum((-1, -2)).clamp_min(1e-24).sqrt())
        return upper

    # 2. p_i / a_i^2 and the start t = a^2 / starts^2; the search variable is log t.
    scaled_weights = tensor(weights) / a.square()[None]
    initial = tensor(base_d)[None].square() / tensor(starts).square()
    with torch.enable_grad():
        logq = initial.clamp_min(1e-12).log().detach().requires_grad_(True)
        initial_log = logq.detach().clone()

        def score():
            """Return the score of the current `logq` (the logarithm of `t`), `[r]`."""
            t = logq.exp()
            # The scale of a / sqrt(t): a ball root by its spectral norm, a box root (no Gram
            # bound: one column per input coordinate) and B by the box bound, plus the error.
            if state.norm == 2:
                radius = spectral(root_cov, t) + box(B, box_cov, row_b, t)
            else:
                radius = box(G, root_cov, row_g, t, False) + box(B, box_cov, row_b, t)
            radius = radius + (t * err.square()).sum(-1).clamp_min(1e-24).sqrt()
            return (scaled_weights * t).sum(-1) / radius.square().clamp_min(1e-24)

        # 3. Twelve Adam steps on the summed log(score), stopping at anything not finite.
        best_score = score().detach()
        best = logq.detach().clone()
        optimizer = torch.optim.Adam([logq], lr=0.15)
        for _ in range(12):
            optimizer.zero_grad()
            value = score()
            if not bool(torch.isfinite(value).all()):
                break
            (-value.clamp_min(1e-24).log().sum()).backward()
            if not bool(torch.isfinite(logq.grad).all()):
                break
            optimizer.step()
            with torch.no_grad():
                # Keep log t within 4 of its starting value, i.e. every axis
                # within a factor exp(2) of where it started.
                logq.copy_(torch.maximum(initial_log - 4, torch.minimum(initial_log + 4, logq)))
                value = score()
                better = torch.isfinite(value) & (value > best_score)
                best = torch.where(better[:, None], logq, best)
                best_score = torch.where(better, value, best_score)
    # 4. The shapes a / sqrt(t) for the best t of every row.
    return (a[None] / best.exp().sqrt()).detach()


@torch.no_grad()
def update_ellipsoids(net, first, session, boxes, *, refresh=False, dual=False,
                      contraction_steps=0):
    """Return new and smaller ellipsoids for the layers of a running solve.

    Called between iteration blocks. Only layers whose ellipsoids `[1 or spec, batch, K, n]`
    and centre are the same for all objectives change; every ellipsoid stays around the layer
    centre.

    1. `refresh`: each member is scaled on the generator sets of the current intervals
       `boxes`; a scale below 1 adds the shrunk member.
    2. `dual`: with the weights `p_i = 2 y_i a_i^2` of the duals of the rows `y` (`a`
       the units of the row), `d_from_duals` proposes a shape for at most two objectives
       per batch element. The enclosed shape is added if its score `sum_i p_i / d_i^2`
       exceeds both 1 (below 1 its multiplier cannot help) and the best score of the layer, by
       a factor `1 + 1e-4`.
    3. `contraction_steps > 0`: each member is rescaled with that many weight steps of
       `optimize_generator_scales`, warm-started from the previous call; a scale below
       `1 - 1e-5` replaces it.

    An added ellipsoid holds ellipsoid 0 where its attempt failed, so every member contains
    the reachable set.

    Args:
        net: The BoundedModule.
        first: The `GeneratorGeometry` of `propagate`, or None.
        session: The running split-PDHG session (its problem, data and dual variables).
        boxes: `{activation name: (lower, upper)}`, the current intervals.
        refresh: Run step 1.
        dual: Run step 2.
        contraction_steps: Weight steps of step 3 (0: skip it).

    Returns:
        `(updates, record)`: the complete new ellipsoids `[1, batch, K', n]` of every
        changed layer by activation name, and a dict for the log.
    """
    started = time.monotonic()
    if first is None:
        return {}, dict(reason='no_generators')
    # The generator sets: on the current intervals for a refresh, else those of propagate.
    generator, intervals = refreshed_generator(net, first, boxes) if refresh else (first, [])
    # The dual variables as blocks; block `layer_count + i` is the row of layer i.
    _, ys = session._unpack(session.z)
    layer_count = len(session.split.problem.layers)
    updates = {}
    records = []
    for i, layer in enumerate(session.split.problem.layers):
        # No ellipsoids: nothing to refresh, and no ellipsoid 0 for proposals.
        if layer.domain.d.shape[-2] == 0:
            continue
        shared = _shared_domain(layer)
        if shared is None:
            continue
        # [1, batch, K, n] and [1, batch, n]; on patches a batch element is one patch.
        d, center = shared
        # The ellipsoids must contain the generator set of the preactivation `target`.
        target = net[layer.name].inputs[0]
        # The present ellipsoids [batch, K, n] and the ellipsoids to add, each [1, batch, 1, n].
        originals = d[0]
        additional = []
        if refresh:
            additional += _refreshed_members(
                generator, layer.name, target, center=center[0], originals=originals,
                records=records)
        if dual:
            additional += _dual_members(
                session, i, ys[layer_count + i], generator, layer.name, target=target,
                center=center[0], originals=originals, records=records)
        # The new ellipsoids: the old members followed by the added ones.
        combined = torch.cat([d] + additional, -2) if additional else d
        if contraction_steps:
            combined = _contracted_members(
                first, generator, layer.name, target, center[0], combined=combined,
                steps=contraction_steps, records=records)
        # Only changed ellipsoids are returned.
        if additional or not torch.equal(combined, d):
            updates[layer.name] = combined
    return updates, dict(
        intervals=intervals,
        layers=records,
        seconds=time.monotonic() - started,
        refresh=refresh,
        dual=dual,
        joint_contraction=bool(contraction_steps),
    )


def _shared_domain(layer):
    """Return the ellipsoids and centre of `layer` if all objectives share them, else None.

    The result is `(d [1, batch, K, n], center [1, batch, n])`.
    """
    d = layer.domain.d
    if d.shape[0] > 1 and not torch.equal(d, d[:1].expand_as(d)):
        return None
    center = layer.domain.zhat
    if center.shape[0] > 1 and not torch.equal(center, center[:1].expand_as(center)):
        return None
    return d[:1], center[:1]


def _refreshed_members(generator, layer_name, target, *, center, originals, records):
    """Return every member of `originals` scaled to the generator set of `generator`.

    Step 1 of `update_ellipsoids`. A member is returned, `[1, batch, 1, n]`, if its scale
    is below 1 for some batch element; the other batch elements get a copy of ellipsoid 0.
    `center` is `[batch, n]`, `originals` `[batch, K, n]`; a record per member is
    appended to `records`.
    """
    batch, features = originals.shape[0], originals.shape[-1]
    additional = []
    for k in range(originals.shape[-2]):
        candidate, detail = generator.enclose(
            target, center, originals[:, k], preserve_center=True)
        new = originals[:, 0].clone()
        accepted = False
        if candidate is not None:
            values = candidate[1].reshape(batch, features)
            for b, entry in enumerate(detail):
                if entry['accepted']:
                    new[b] = values[b]
                    accepted = True
        records.append(
            dict(layer=layer_name, kind='refresh', index=k, accepted=accepted, details=detail))
        if accepted:
            additional.append(new[None, :, None, :])
    return additional


def _dual_members(session, i, y, generator, layer_name, *, target, center, originals, records):
    """Return new members shaped by the dual variables of the rows of layer `i`.

    Step 2 of `update_ellipsoids`: `y` is the dual block of the rows of the layer,
    `center` `[batch, n]` and `originals` `[batch, K, n]`. Each returned member is
    `[1, batch, 1, n]`; a record per proposal is appended to `records`.
    """
    states = generator.get(target)
    if states is None or not bool((originals > 0).all()):
        return []
    batch, features = originals.shape[0], originals.shape[-1]
    # 1. Weights p_i = 2 y_i a_i^2 [spec, batch, n]: a the units of the row, y its dual variable
    #    per neuron.
    data = session.split.data[i]
    geometry_dtype = generator.dtype
    y = data['rows'].adjoint(y)
    weights = (
        2
        * y.to(geometry_dtype).clamp_min(0)
        * data['d'].to(geometry_dtype).square()
    ).reshape(*session.split.leading, features)
    # 2. Per batch element the objective with the largest summed weight, then the one with
    #    normalized weights farthest from it; at most two [batch].
    normalized = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
    selected = weights.sum(-1).argmax(0)
    distance = torch.full_like(weights[..., 0], float('inf'))
    selections = []
    for _ in range(min(2, weights.shape[0])):
        selections.append(selected)
        chosen = normalized[selected, torch.arange(batch, device=weights.device)]
        distance = torch.minimum(distance, (normalized - chosen[None]).square().sum(-1))
        selected = distance.argmax(0)
    # 3. A proposal per selection and batch element [selections, batch, n], from the member
    #    with the best score sum_i p_i / d_i^2 (`current`).
    proposed = originals[:, 0][None].expand(len(selections), batch, features).clone()
    requested = []
    for b, state in enumerate(states):
        p = torch.stack([weights[s[b], b] for s in selections])
        current = (p[:, None, :] / originals[b].to(p).square()[None]).sum(-1)
        best = current.argmax(-1)
        candidate = d_from_duals(
            state, center[b], originals[b, 0], originals[b, best], p, originals.device)
        proposed[:, b] = torch.as_tensor(
            candidate, device=originals.device, dtype=originals.dtype)
        requested.append((p, current.amax(-1)))
    # 4. Scale every proposal (above 1 too: it need not contain the set); keep it if its score
    #    beats 1 and the best score of the layer.
    additional = []
    for j, selected in enumerate(selections):
        candidate, detail = generator.enclose(
            target, center, proposed[j], preserve_center=True, allow_expansion=True)
        new = originals[:, 0].clone()
        accepted = False
        values = []
        if candidate is not None:
            certified = candidate[1].reshape(batch, features)
            for b, item in enumerate(detail):
                weight, old = requested[b]
                score = float((weight[j] / certified[b].to(weight).square()).sum())
                gate = bool(item['accepted'] and score > max(1.0, float(old[j])) * (1 + 1e-4))
                values.append(dict(old_weight=float(old[j]), new_weight=score, accepted=gate))
                if gate:
                    new[b] = certified[b]
                    accepted = True
        records.append(dict(layer=layer_name, kind='dual', accepted=accepted,
                            selected_rows=selected.cpu().tolist(), weights=values,
                            details=detail))
        if accepted:
            additional.append(new[None, :, None, :])
    return additional


def _contracted_members(first, generator, layer_name, target, center, *, combined, steps,
                        records):
    """Return `combined` with every member rescaled by optimized weights where that shrinks it.

    Step 3 of `update_ellipsoids`: a scale below `1 - 1e-5` replaces the member,
    rounded up. The weights warm-start from `first.warm_weights` and are stored there.
    `center` is `[batch, n]` and `combined` `[1, batch, K', n]`; a record per batch
    element is appended to `records`.
    """
    states = generator.get(target)
    combined = combined.clone()
    if states is None:
        return combined
    for b, state in enumerate(states):
        if state.norm not in (2, math.inf) or without_generators(state):
            continue
        started = time.monotonic()
        candidates = combined[0, b].to(state.center)
        scales, detail = optimize_generator_scales(
            state, center[b], candidates, steps=steps,
            initial_weights=first.warm_weights.get((target.name, b)))
        first.warm_weights[target.name, b] = detail['weights']
        values = torch.nextafter((candidates * scales[:, None]).to(combined),
                                 torch.full_like(combined[0, b], torch.inf))
        accept = torch.isfinite(scales) & (scales < 1 - 1e-5)
        combined[0, b] = torch.where(accept[:, None], values, combined[0, b])
        records.append(dict(
            layer=layer_name,
            kind='joint_contraction',
            batch=b,
            root_norm=float(state.norm),
            root_columns=state.root.shape[1],
            accepted=int(accept.sum()),
            members=len(scales),
            axis_scales=scales.tolist(),
            warm_started_members=detail['warm_started_members'],
            seconds=time.monotonic() - started,
            dtype=str(state.center.dtype),
        ))
    return combined


# ----------------------------------------------------------------------
# Ellipsoids shaped by the multipliers of a solve
#
# One ellipsoid costs eta / 2 with eta = max_i a_i^2 [m_i]_+: an ellipsoid narrower where
# a_i^2 m_i is largest lowers eta, even if it is wider elsewhere.
# ----------------------------------------------------------------------
def _generator_shape(generator, target, like):
    """Return the shape of `GeneratorGeometry.row_shape`, not rounded, `[batch, n]`.

    Read through `generator.get` so that it works on patches too (problem.PatchGenerator).
    None without a generator set.
    """
    states = generator.get(target)
    if states is None:
        return None
    rows = torch.stack([
        (s.box.square().sum(-1) + s.root.square().sum(-1)).sqrt() + s.error for s in states
    ]).to(like)
    return torch.maximum(rows, rows.amax(-1, keepdim=True) * 1e-9)


@torch.no_grad()
def ellipsoids_from_m(net, generator, session, count):
    """Add `count - 1` ellipsoids to every layer, shaped by the m of its objectives.

    Called once, after half of the iterations of a fresh call, if `sdp_ellipsoid_count` is
    above 1. With `m` of the best multipliers so far (row `s` per objective) and `u` the
    units of the row,

        eta_s = max_i [m_si]_+ u_i^2,    profile_s = [m_s]_+ u^2 / eta_s,
        proposal = a / sqrt(max(profile_s, 1e-3)),

    where `a` contains the reachable set around the layer centre (the ellipsoid the theorem
    designates, else the enclosed generator shape). A proposal is kept if `enclose` scales
    it below 1, else `a` is copied. Per batch element the objectives are the largest
    `eta_s`, then the profiles farthest from those used. Layers whose ellipsoids or centre
    differ between objectives are skipped.

    Args:
        net: The BoundedModule.
        generator: The `GeneratorGeometry` of the call, or None.
        session: The running split-PDHG session (its problem and best multipliers).
        count: Total number of ellipsoids per layer.

    Returns:
        `(updates, records)`, `updates` `{activation name: semi-axes [1, batch, K', n]}`.
    """
    from ..problem import cast_problem, layer_local_terms

    if generator is None or count <= 1:
        return {}, []
    p, c, states = cast_problem(
        session.split.problem,
        session.split.coefficient,
        session.split.decode(session.bestx),
        torch.float64,
    )
    dtype = session.split.coefficient.dtype
    updates, records = {}, []
    # From the last layer to the first, as a backward pass: m and slope g of the layer, then
    # the coefficient for the layer in front.
    for i in reversed(range(len(p.layers))):
        layer = p.layers[i]
        m, g, _ = layer_local_terms(c, layer, states[layer.name])
        c = layer.link.apply(g)
        present = layer.domain.d
        centers = torch.broadcast_to(layer.domain.zhat, m.shape)
        if (not torch.equal(present, present[:1].expand_as(present))
                or not torch.equal(centers, centers[:1].expand_as(centers))):
            continue
        rows, batch, features = m.shape
        target = net[layer.name].inputs[0]
        # [batch, n]: on patches a batch element is one patch.
        fixed_center = centers[0].to(dtype)
        # `a` [1, batch, n]: the designated ellipsoid, or the generator
        # set's own shape around the centre.
        designated = layer.form.eliminated
        if designated is not None:
            a = present[:1, :, designated, :]
        else:
            shape = _generator_shape(generator, target, fixed_center)
            if shape is None:
                continue
            enclosed, detail = generator.enclose(
                target, fixed_center, shape, preserve_center=True, allow_expansion=True)
            if enclosed is None or not all(record['accepted'] for record in detail):
                continue
            a = enclosed[1].reshape(1, batch, features).double()
        units = session.split.data[i]['d'].reshape(rows, batch, features).to(m)
        # 1. [m]_+ u^2 [spec, batch, n], eta [spec, batch] and the profiles
        #    [spec, batch, n] (zero for an objective with m = 0).
        positive = m.clamp_min(0) * units.square()
        eta = positive.amax(-1)
        profiles = torch.where(
            eta[..., None] > 0, positive / eta[..., None].clamp_min(1e-300), 0.0
        )
        # 2. First the largest eta; distance is that of every profile to the nearest one used.
        selected = eta.argmax(0)
        distance = torch.full_like(eta, float('inf'))
        # The set starts with the ellipsoids of the layer, [1, batch, K, n].
        members = [present[:1]]
        # 3. One further ellipsoid per pass.
        for index in range(1, count):
            # The profile of the selected objective, [batch, n], and the
            # proposal: wider where the profile is small.
            profile = profiles[selected, torch.arange(batch, device=eta.device)]
            proposal = a[0] / profile.clamp_min(1e-3).sqrt()
            candidate, detail = generator.enclose(
                target, fixed_center, proposal.to(dtype), preserve_center=True
            )
            # `a`, replaced by the scaled proposal where it was accepted.
            new_d = a[:1].clone()
            if candidate is not None:
                certified = candidate[1].reshape(batch, features).double()
                for b, record in enumerate(detail):
                    if record['accepted']:
                        new_d[0, b] = certified[b]
            members.append(new_d.unsqueeze(-2))
            records.append(
                dict(
                    layer=layer.name,
                    index=index,
                    selected_rows=selected.cpu().tolist(),
                    details=detail,
                    accepted=any(r['accepted'] for r in detail),
                )
            )
            # The next objective: the one farthest from all profiles used.
            distance = torch.minimum(distance, (profiles - profile[None]).square().mean(-1))
            selected = distance.argmax(0)
        updates[layer.name] = torch.cat(members, -2).to(dtype)
    return updates, records


# ----------------------------------------------------------------------
# The first ellipsoid of every layer
# ----------------------------------------------------------------------
class LayerEllipsoid(NamedTuple):
    """The centre and first ellipsoid of one activation layer, `[batch, *neuron shape]`.

    Every reachable preactivation `z` has `sum_i (z_i - center_i)^2 / axes_i^2 <= 1`.
    """

    center: Tensor  # zhat
    d: Tensor  # semi-axes d; zero means the coordinate is fixed


def propagate(net, intervals=None):
    """Return the centre and first ellipsoid of every activation layer, from its generator set.

    Args:
        net: The BoundedModule, holding the current input.
        intervals: `{node name: (lower, upper)}` of the activation inputs; defaults to the
            bounds stored on the nodes.

    Returns:
        `(ellipsoids, generator)`: `{activation name: LayerEllipsoid}` and the
        `GeneratorGeometry` that `ellipsoids_from_m` and
        `update_ellipsoids` continue from.
    """
    # 1. The intervals of the inputs of the activations.
    bounds = {}
    for activation in net.get_enabled_alpha_activations():
        node = activation.inputs[0]
        lower, upper = (intervals or {}).get(node.name, (node.lower, node.upper))
        if lower is None or upper is None:
            raise ValueError(f'{node.name}: the input of {activation.name} has no interval.')
        bounds[node.name] = (lower, upper)
    # 2. The generator sets (computed when first asked for).
    generator = GeneratorGeometry(net, bounds, dtype=torch.float64)
    # 3. The ellipsoid of every layer.
    ellipsoids = {
        activation.name: LayerEllipsoid(*generator.first_ellipsoid(activation.inputs[0]))
        for activation in net.get_enabled_alpha_activations()
    }
    return ellipsoids, generator
