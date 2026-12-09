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
"""General bound of one activation layer, c^T sigma(z) >= g^T z + h.

In the notation of "Semidefinite Bound Propagation", Lemma 1 (sector bounds) and Lemma 2
(quadratic bounds) together give, with m = m_s + m_q and g = g_s + g_q,

    c^T sigma(z)  >=  g^T z + h_s + h_q - .5 sum_i m_i (z_i - zhat_i)^2.        (local)

The last term is bounded over the ellipsoids (Theorem 1 there) or over the affine image of the
input set (Theorem 3 of "Affine-Image Propagation"); see theorem/form.py. Leading dimensions
broadcast ([spec, batch] in a backward pass).

Names: Z_tilde are the anchors, sigma_Z is sigma at the anchors, d are the semi-axes and
B_hat = zhat - Z_tilde. e = G - .5 (A_lower + A_upper) Omega is stored in place of G, so that
Phi = |e| + .5 |A_upper - A_lower| |Omega| stays exact in float32.
"""

from typing import NamedTuple, Optional

import torch
from torch import Tensor


class Sectors(NamedTuple):
    """The sector bounds (2) of one layer, `s` per neuron, all `[..., n, s]`.

    `A_lower <= (sigma(z) - sigma(Z_tilde)) / (z - Z_tilde) <= A_upper`. With anchored
    quadratic bounds, `sigma_Z` is `sigma(Z_tilde) - sigma(anchor)`.
    """
    Z_tilde: Tensor
    sigma_Z: Tensor
    A_lower: Tensor
    A_upper: Tensor
    # Bound on the rounding error of `sigma_Z` (None: exact).
    sigma_error: Optional[Tensor] = None


class QuadraticBounds(NamedTuple):
    """The quadratic bounds (3) of one layer, `q` pairs per neuron, `[..., n, q]`.

        .5 C_lower z^2 + P_lower z + Q_lower <= sigma(z) <= .5 C_upper z^2 + P_upper z + Q_upper.

    The last pair is the constant range of sigma. With an `anchor` `a` (`[..., n, 1]`) they
    bound `sigma(z) - sigma(a)` in powers of `z - a`, which avoids cancellation in float32.
    `crown_weight` (`[..., n, 1]`) is no constraint; it tells an optimizer that the CROWN
    lower line is that weight on pair 0 plus the rest on the range pair (None: pair 0 is the
    CROWN line).
    """
    C_lower: Tensor
    P_lower: Tensor
    Q_lower: Tensor
    C_upper: Tensor
    P_upper: Tensor
    Q_upper: Tensor
    anchor: Optional[Tensor] = None          # a
    anchor_value: Optional[Tensor] = None    # sigma(a)
    # Bound on the rounding error of `anchor_value`.
    anchor_value_error: Optional[Tensor] = None
    crown_weight: Optional[Tensor] = None


class Multipliers(NamedTuple):
    """The multipliers (dual variables) of one layer for one objective.

    `Lambda`, `e`, `Omega` are `[..., n, s]` (None without sectors), `Gamma_lower` and
    `Gamma_upper` `[..., n, q]`; `e` and `Omega` are free, the others nonnegative.
    `eta` holds the ellipsoid multipliers from `form.first_free` on (theorem/form.py);
    `log_l` `[..., n_in]` is `log l` of an affine image's `M` (None: `l = 1`).
    """
    Gamma_lower: Tensor
    Gamma_upper: Tensor
    Lambda: Optional[Tensor] = None
    e: Optional[Tensor] = None
    Omega: Optional[Tensor] = None
    eta: Optional[Tensor] = None
    log_l: Optional[Tensor] = None


def complete_allocation(c, Omega, Gamma_lower, Gamma_upper):
    """Make `c = Omega 1 + (Gamma_lower - Gamma_upper) 1` hold exactly.

    What the multipliers leave of `c` goes to the lower (if positive) or upper (if negative)
    multiplier of the last pair, the range of sigma, so both stay nonnegative.
    Returns `(Gamma_lower, Gamma_upper)`.
    """
    allocated = (Gamma_lower - Gamma_upper).sum(-1)
    if Omega is not None:
        # Same order of operations as c - sum(Omega) - sum(Gamma difference).
        missing = c - Omega.sum(-1) - allocated
    else:
        missing = c - allocated
    Gamma_lower = Gamma_lower.clone()
    Gamma_upper = Gamma_upper.clone()
    Gamma_lower[..., -1] = Gamma_lower[..., -1] + missing.clamp_min(0)
    Gamma_upper[..., -1] = Gamma_upper[..., -1] + (-missing).clamp_min(0)
    return Gamma_lower, Gamma_upper


def sector_terms(c, zhat, sectors, Lambda, e, Omega):
    """Return `(m_s, g_s, h_s)` of Lemma 1, `[..., n]`, `[..., n]`, `[...]`.

    All are zero without sectors.

        m_s = Lambda 1,    g_s = (G - Lambda B_hat) 1,
        h_s = sum_ij [ Omega sigma(Z_tilde) - (G - Lambda B_hat) Z_tilde
                       + .5 Lambda B_hat^2 - .5 Phi^2 / Lambda ],

    which is the printed form with `(G + Lambda Z_tilde) 1 - zhat m_s` written out. For
    `Lambda = 0` the last term is zero where `Phi = 0` and infinite elsewhere.
    """
    if sectors is None:
        zero = c * 0
        return zero, zero, zero.sum(-1)
    B_hat = zhat.unsqueeze(-1) - sectors.Z_tilde
    delta = 0.5 * (sectors.A_upper - sectors.A_lower).abs()
    G = e + 0.5 * (sectors.A_lower + sectors.A_upper) * Omega - Lambda * B_hat
    Phi = e.abs() + delta * Omega.abs()
    positive = Lambda > 0
    half_square = 0.5 * Phi.square() / torch.where(positive, Lambda, torch.ones_like(Lambda))
    half_square = torch.where(positive, half_square, torch.where(
        Phi == 0, torch.zeros_like(half_square), torch.full_like(half_square, float('inf'))))
    m_s = Lambda.sum(-1)
    g_s = G.sum(-1)
    h_s = (Omega * sectors.sigma_Z - G * sectors.Z_tilde
           + 0.5 * Lambda * B_hat.square() - half_square).sum(dim=(-2, -1))
    if sectors.sigma_error is not None:
        # sigma(Z_tilde) is only known up to this error; assume the worse sign.
        h_s = h_s - (sectors.sigma_error * Omega.abs()).sum(dim=(-2, -1))
    return m_s, g_s, h_s


def quadratic_bound_terms(zhat, quadratic_bounds, Gamma_lower, Gamma_upper):
    """Return `(m_q, g_q, h_q)` of Lemma 2, `[..., n]`, `[..., n]`, `[...]`.

        m_q = (C_upper Gamma_upper - C_lower Gamma_lower) 1,
        g_q = (P_lower Gamma_lower - P_upper Gamma_upper) 1 - zhat m_q,
        h_q = <Q_lower, Gamma_lower> - <Q_upper, Gamma_upper> + .5 zhat^T diag(m_q) zhat.

    Anchored bounds use powers of `z - a` and bound `sigma(z) - sigma(a)`
    (`anchor_term` adds `sigma(a)`).
    """
    p = quadratic_bounds
    m_q = (p.C_upper * Gamma_upper - p.C_lower * Gamma_lower).sum(-1)
    slope = (p.P_lower * Gamma_lower - p.P_upper * Gamma_upper).sum(-1)
    if p.anchor is None:
        g_q = slope - zhat * m_q
        h_q = ((p.Q_lower * Gamma_lower - p.Q_upper * Gamma_upper).sum(dim=(-2, -1))
               + 0.5 * (zhat.square() * m_q).sum(-1))
        return m_q, g_q, h_q
    bias = (p.Q_lower * Gamma_lower - p.Q_upper * Gamma_upper).sum(-1)
    anchor = p.anchor.squeeze(-1)
    g_q = slope + (anchor - zhat) * m_q
    # (zhat^2 - a^2) is kept factored: with a = zhat it is exactly zero.
    h_q = (bias - anchor * slope
           + 0.5 * (zhat - anchor) * (zhat + anchor) * m_q).sum(-1)
    return m_q, g_q, h_q


def anchor_term(c, quadratic_bounds):
    """Return the constant `sum_i (c_i sigma(a_i) - |c_i| error_i)` of anchored bounds.

    It is 0 without an anchor. Anchored bounds describe `sigma(z) - sigma(a)` and their
    multipliers add up to `c`, so `c sigma(a)` is added once per neuron, with the worse sign
    of its rounding error.
    """
    if quadratic_bounds.anchor is None:
        return c.sum(-1) * 0
    return (c * quadratic_bounds.anchor_value.squeeze(-1)
            - c.abs() * quadratic_bounds.anchor_value_error.squeeze(-1)).sum(-1)


def local_terms(c, zhat, sectors, quadratic_bounds, multipliers):
    """Return `(m, g, h0)` of (local) from Lemmas 1 and 2.

    The multipliers must add up to `c` (`complete_allocation`).
    """
    m_s, g_s, h_s = sector_terms(
        c, zhat, sectors, multipliers.Lambda, multipliers.e, multipliers.Omega)
    m_q, g_q, h_q = quadratic_bound_terms(
        zhat, quadratic_bounds, multipliers.Gamma_lower, multipliers.Gamma_upper)
    return m_s + m_q, g_s + g_q, h_s + h_q + anchor_term(c, quadratic_bounds)


def ellipsoid_multipliers(m, d, free_eta=None):
    """Return all `K` multipliers `eta` of Theorem 1, the first one eliminated (eq. 5).

    `eta_0` is the smallest value that gives

        sum_k eta_k / d_{k,i}^2  >=  m_i      for every neuron i,               (cover)

    so that `.5 sum_i m_i (z_i - zhat_i)^2 <= .5 sum_k eta_k` on the ellipsoids. A neuron with
    a zero semi-axis is fixed at the centre and left out.

    Args:
        m: Curvature of the local bound, `[..., n]`.
        d: Semi-axes of the ellipsoids, `[..., K, n]`.
        free_eta: The other multipliers, `[..., K-1]`, nonnegative (None when K = 1).

    Returns:
        `eta` `[..., K]`.
    """
    count = d.shape[-2]
    if free_eta is None:
        if count != 1:
            raise ValueError(f'{count} ellipsoids need {count - 1} free multipliers.')
        free_eta = m.new_empty((*m.shape[:-1], 0))
    if free_eta.shape[-1] != count - 1:
        raise ValueError(
            f'{count} ellipsoids need {count - 1} free multipliers, got '
            f'{free_eta.shape[-1]}.')
    if bool((free_eta < 0).any()):
        raise ValueError('Ellipsoid multipliers must be nonnegative.')

    # A neuron takes part only if every ellipsoid has a positive axis there.
    active = d.gt(0).all(dim=-2)
    m_moving = torch.where(active, m, torch.zeros_like(m))
    first = d[..., 0, :]
    if count == 1:
        covered = torch.zeros_like(m_moving)
    else:
        others = d[..., 1:, :]
        positive = others > 0
        inverse_square = torch.where(
            positive,
            torch.where(positive, others, torch.ones_like(others)).square().reciprocal(),
            torch.zeros_like(others))
        # What eta_1 .. eta_{K-1} already cover, per neuron.
        covered = (free_eta.unsqueeze(-1) * inverse_square).sum(dim=-2)
        covered = torch.where(active, covered, torch.zeros_like(covered))
    eta_0 = (first.square() * (m_moving - covered)).amax(dim=-1).clamp_min(0)

    if count > 1:
        # (cover) compares rounded numbers: check it in the scale of ellipsoid 0 and add a
        # rounding allowance. Rows whose free multipliers are all zero keep eta_0 as computed.
        base = first.square()
        safe = torch.where(others > 0, others, torch.ones_like(others))
        covered_0 = (free_eta[..., None] * (base.unsqueeze(-2) / safe.square())).sum(-2)
        wanted = torch.where(active, m * base, torch.zeros_like(m))
        required = (wanted - covered_0).amax(-1).clamp_min(0)
        allowance = (8 * count * torch.finfo(m.dtype).eps
                     * (wanted.abs() + covered_0.abs()).amax(-1))
        guarded = torch.maximum(eta_0, required) + allowance
        eta_0 = torch.where((free_eta != 0).any(-1), guarded, eta_0)
    return torch.cat((eta_0.unsqueeze(-1),
                      free_eta.expand(*eta_0.shape, count - 1)), dim=-1)


def gamma(M):
    """Return `gamma_i(M) = max(0, M_ii + sum_{j != i} |M_ij|)`, `[..., n]`, of `M`.

    `M` is `[..., n, n]`.
    """
    diagonal = M.diagonal(dim1=-2, dim2=-1)
    return (diagonal + M.abs().sum(-1) - diagonal.abs()).clamp_min(0)


def relax(c, zhat, sectors, quadratic_bounds, multipliers, d, form):
    """Return `(g, h)` of a layer with `c^T sigma(z) >= g^T z + h`.

    This is (local) with the term of `form`: `h = h_s + h_q - .5 term`, where `form.term`
    gives `sum_k eta_k` (plus `||gamma(M)||` in the affine-image form).

    Args:
        c: Coefficient on the activation output, `[..., n]`.
        zhat: Centre of the layer, `[..., n]`.
        sectors: `Sectors` or None.
        quadratic_bounds: `QuadraticBounds`.
        multipliers: `Multipliers`. The range multipliers are completed here, so
            `c = Omega 1 + (Gamma_lower - Gamma_upper) 1` need not hold yet.
        d: Semi-axes of the ellipsoids around `zhat`, `[..., K, n]`.
        form: theorem.form.EllipsoidForm or AffineImageForm.

    Returns:
        `g` `[..., n]` and `h` `[...]`.
    """
    Gamma_lower, Gamma_upper = complete_allocation(
        c, multipliers.Omega, multipliers.Gamma_lower, multipliers.Gamma_upper)
    m, g, h0 = local_terms(
        c, zhat, sectors, quadratic_bounds, multipliers._replace(
            Gamma_lower=Gamma_lower, Gamma_upper=Gamma_upper))
    term, _ = form.term(m, d, multipliers.eta, multipliers.log_l)
    return g, h0 - 0.5 * term
