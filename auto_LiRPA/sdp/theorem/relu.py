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
"""Bound of a ReLU layer: Corollary 1 of "Affine-Image Propagation", in its notation.

For c on the output, any g, and lambda_i, tau_i, lambda_z >= 0,

    g^T z + h  <=  c^T ReLU(z)    on  E(zhat, rho ||W||_2), [z_lower, z_upper] and {W x + b},

    h = -q^T tau - 1/2 ( ||gamma(M)||_inf + (rho ||W||_2)^2 lambda_z - lambda^T zhat^2
                         + sum_i phi_i^2 / lambda_i ),
    M = rho^2 diag(l)^-1 W^T diag(lambda - lambda_z 1) W diag(l),
    phi_i = min(phi1_i, phi2_i, 0),
    phi1 = c - g - (p - 1) tau - lambda zhat,    phi2 = g + p tau + lambda zhat,

with the chord y <= p z + q. lambda_z = 0 gives Theorem 1 there, and lambda_i = lambda_z gives
SDP-CROWN (the ellipsoid form of theorem/form.py). Two additions to the printed statement:

    * On an unstable neuron, y <= U with U = ReLU(z_upper) is a quadratic bound with C = P = 0:
      phi_i^2 / (2 lambda_i) becomes the minimum over w >= 0 of
      w U + min(phi1 + w, phi2, 0)^2 / (2 lambda_i).
    * A stable neuron keeps its interval [z_lower, z_upper], where the printed statement only
      has z >= 0 or z <= 0.

`phi_term` computes this term in closed form. Arguments are [..., n] and broadcast.
"""

import torch

from .form import EllipsoidForm

UNSTABLE, ACTIVE, INACTIVE = 0, 1, 2


def kinds_of(A_lower, A_upper):
    """Return the case of each neuron from the slopes of its sector at zero, `[..., n]`.

    `[0, 1]`: unstable, `[1, 1]`: active, `[0, 0]`: inactive. None if any other pair occurs
    (not a sector of constraints/layer.py).
    """
    unstable = (A_lower == 0) & (A_upper == 1)
    active = (A_lower == 1) & (A_upper == 1)
    inactive = (A_lower == 0) & (A_upper == 0)
    if not bool((unstable | active | inactive).all()):
        return None
    kind = torch.full_like(A_lower, UNSTABLE, dtype=torch.int8)
    kind = torch.where(active, torch.full_like(kind, ACTIVE), kind)
    return torch.where(inactive, torch.full_like(kind, INACTIVE), kind)


def phi_solution(phi1, phi2, lam, kind, U, L, Q0):
    """Return the maximizer `(a, b, t)` of `a (phi1 + phi2) + b phi2 - (lambda / 2) t^2`.

    The maximum is over the set Y below; its value is `phi_term`. `t` is `2 a + b`
    (unstable) or `b`. With `U = ReLU(z_upper)`, `L = ReLU(z_lower)` and
    `Q0 = ReLU(-z_upper)`, the best intercept of `y >= z`, Y is

        unstable   -U <= a <= -L,   a + b <= -Q0
        active     -U <= a <= -L,   b = -a
        inactive   a = 0,           b <= -Q0.

    For `lambda = 0`, `t` is unused and `a` is the end of its interval that the sign of
    `phi1` picks.
    """
    positive = lam > 0
    safe = torch.where(positive, lam, torch.ones_like(lam))
    # unstable
    stationary = (Q0 + phi1 / safe).clamp(min=-U, max=-L)
    a_u = torch.where(phi1 > phi2, -L, stationary)
    a_u = torch.where(positive, a_u, torch.where(phi1 >= 0, -L, -U))
    t_u = torch.where(positive, torch.minimum(phi2 / safe, a_u - Q0), a_u - Q0)
    # active
    a_a = torch.where(positive, (phi1 / safe).clamp(min=-U, max=-L),
                      torch.where(phi1 >= 0, -L, -U))
    # inactive
    t_i = torch.where(positive, torch.minimum(phi2 / safe, -Q0), -Q0)
    a = torch.where(kind == UNSTABLE, a_u, torch.where(kind == ACTIVE, a_a, torch.zeros_like(a_u)))
    t = torch.where(kind == UNSTABLE, t_u, torch.where(kind == ACTIVE, -a_a, t_i))
    b = torch.where(kind == UNSTABLE, t_u - 2 * a_u, t)
    return a, b, t


def phi_term(phi1, phi2, lam, kind, U, L, Q0):
    """Return `phi^2 / (2 lambda)` with the additions of the module docstring, `[..., n]`.

    `+inf` where `lambda = 0` and `phi2 < 0`.
    """
    a, b, t = phi_solution(phi1, phi2, lam, kind, U, L, Q0)
    value = a * (phi1 + phi2) + b * phi2 - 0.5 * lam * t.square()
    return torch.where((lam > 0) | (phi2 >= 0), value, torch.full_like(value, torch.inf))


def general_multipliers(phi1, phi2, lam, kind, U, L, Q0):
    """Return the multipliers of the general form (theorem/general.py) that attain `phi_term`.

    The result is `(Omega, e, Gamma_lower_0, Gamma_lower_1, w)`, `[..., n]` each (`w` is
    `Gamma_upper` of the range pair). With `Gamma_upper_0 = tau` and `Lambda = lambda` they
    solve `Omega + Gamma_lower_0 + Gamma_lower_1 - w = phi1 + phi2` and
    `e + A Omega + Gamma_lower_0 = phi2` (`A` the middle slope of the sector). For
    `lambda = 0` a negative `phi2` cannot be attained; where rounding makes it slightly
    negative (the CROWN start, exactly `phi2 = 0`), `Gamma_lower_0 = 0` and the multipliers
    pass on `g - phi2` instead of `g`.
    """
    _, b, t = phi_solution(phi1, phi2, lam, kind, U, L, Q0)
    zero = torch.zeros_like(phi1)
    positive = lam > 0
    # unstable
    omega_u = 2 * lam * t
    lower0_u = phi2 - lam * t
    e_u = torch.where((lower0_u < 0) & positive, lower0_u, zero)
    lower0_u = lower0_u.clamp_min(0)
    # active
    e_a = lam * b
    omega_a = phi2 - e_a
    # inactive
    e_i = lam * b
    lower0_i = phi2 - e_i
    e_i = torch.where((lower0_i < 0) & positive, e_i + lower0_i, e_i)
    lower0_i = lower0_i.clamp_min(0)
    omega_i = phi1 + phi2 - lower0_i
    unstable, active = kind == UNSTABLE, kind == ACTIVE
    Omega = torch.where(unstable, omega_u, torch.where(active, omega_a, omega_i))
    e = torch.where(unstable, e_u, torch.where(active, e_a, e_i))
    lower0 = torch.where(unstable, lower0_u, torch.where(active, zero, lower0_i))
    rest = phi1 + phi2 - Omega - lower0
    return Omega, e, lower0, rest.clamp_min(0), (-rest).clamp_min(0)


# ----------------------------------------------------------------------
# A chain of ReLU layers
# ----------------------------------------------------------------------
def _safe(value):
    return torch.where(value != 0, value, torch.ones_like(value))


def interval_data(lower, upper):
    """Return `U, L, Q0, p, q` of ReLU neurons on `[lower, upper]`.

    `y <= p z + q` is the library's CROWN upper line. Differentiable in the interval; no rounding
    allowance (the constraints of the reported bound come from constraints/layer.py).
    """
    from ...operators.relu import BoundRelu
    p, q = BoundRelu._relu_upper_bound(lower, upper, 0.)
    return upper.clamp_min(0), lower.clamp_min(0), (-upper).clamp_min(0), p, q


def relu_standard_layer(layer):
    """Whether a layer has exactly the ReLU constraints of constraints/layer.py.

    One sector at zero with the slopes `[0, 1]`, `[1, 1]` or `[0, 0]`, and two pairs
    without curvature: pair 0 with the lower line `y >= z + Q0` and the range pair (slopes 0).
    Entries in the padding of patches (all data zero) are allowed.
    """
    sectors, p = layer.constraints.sectors, layer.constraints.quadratic_bounds
    if sectors is None or sectors.Z_tilde.shape[-1] != 1 or p.P_lower.shape[-1] != 2:
        return False
    if kinds_of(sectors.A_lower[..., 0], sectors.A_upper[..., 0]) is None:
        return False
    if bool((sectors.Z_tilde != 0).any()):
        return False
    if bool((p.C_lower != 0).any()) or bool((p.C_upper != 0).any()):
        return False
    if bool((p.P_lower[..., 1] != 0).any()) or bool((p.P_upper[..., 1] != 0).any()):
        return False
    real = p.P_lower[..., 0] == 1
    padding = ((p.P_lower[..., 0] == 0) & (p.P_upper[..., 0] == 0)
               & (p.Q_lower == 0).all(-1) & (p.Q_upper == 0).all(-1))
    return bool((real | padding).all())


class ReluTheoremProblem:
    """A chain of ReLU layers in the variables of Corollary 1 (for the Adam optimizer).

    The variables `x` `[rows, size]` are, per layer, `g [n]`, `tau [n]` and either
    `eta_1 / 0.1 [1]` (ellipsoid form: `lambda_j = eta_1 / d_{1,j}^2`, on a ball the
    `lambda_z` of every neuron) or `lambda [n]` (affine-image form,
    `lambda_j = lambda_unit_j x_j`); then the other `eta` (on a ball the affine-image form has
    `eta = (rho ||W||_2)^2 lambda_z`) and the split multipliers. `relu[i]` holds the neuron
    data of layer `i`.

    Args:
        general: The SplitBoundProblem it is built from (data, maps, input set, start and
            scales).
        g_form: 'free', or 'alpha-crown' to keep `g` in the form of alpha-CROWN, as in the
            SDP-CROWN paper.
        upper_line: False leaves out `y <= U`.
        states: Multipliers with `relu_offset` (from `decode`); they start `g, tau` at
            the CROWN choice for this problem's `c` plus those offsets, so that a BaB child
            follows the change of `c`.
    """

    # The U of a neuron without the line y <= U: its multiplier is then zero. The constraints of
    # the reported bound keep the true intercept, so float32 rounding is not multiplied by this.
    no_upper_line = 1e6

    def __init__(self, general, g_form='free', upper_line=True, states=None):
        self.general, self.g_form, self.upper_line = general, g_form, upper_line
        # x holds g, tau themselves; relative (Adam, see to_relative): their offsets from the
        # CROWN choice for c, in units of lambda d^2.
        self.relative = False
        for name in ('problem', 'coefficient', 'leading', 'rows', 'links', 'c', 'nominal',
                     'root_support', 'base_constant', 'data', 'beta'):
            setattr(self, name, getattr(general, name))
        self.relu = [self._layer_data(i) for i in range(len(self.problem.layers))]
        size = self._variable_layout()
        self.initial = self.coefficient.new_zeros(self.rows, size)
        self._from_general(general.initial, self.initial)
        if states and self.g_form == 'free':
            self._apply_offsets(states)

    def _crown_choice(self, r, c):
        """Return `(g, tau)` of the CROWN choice for `c` [rows, n], as at `lambda = 0`."""
        return torch.where(c >= 0, r['alpha'] * c, r['p'] * c), (-c).clamp_min(0)

    @torch.no_grad()
    def to_relative(self, x):
        """Return `x` (`g, tau` themselves) with `g, tau` as the relative variables.

        The relative form is `g = crown_g(c) + lambda d^2 g_scale x_g`, the same for `tau`;
        the variables are 0 where `lambda = 0`.
        """
        relative, self.relative = self.relative, False
        try:
            out = x.clone()
            for i, r, c, g, tau, lam, *_ in self._layers(x):
                s = lam * self.data[i]['d'].square()
                crown_g, crown_tau = self._crown_choice(r, c)
                live = r['real'] & (s > 0)
                og, ot, _ = self.unpack(out, i)
                og.copy_(torch.where(live, (g - crown_g) / _safe(s * r['g_scale']),
                                     torch.zeros_like(g)))
                ot.copy_(torch.where(live, (tau - crown_tau) / _safe(s * r['tau_scale']),
                                     torch.zeros_like(tau)))
        finally:
            self.relative = relative
        return out

    @torch.no_grad()
    def _apply_offsets(self, states):
        """Set `g, tau` of `initial` to the CROWN choice for its `c` plus `relu_offset`.

        The layers are visited from the output back.
        """
        for i in reversed(range(len(self.relu))):
            state = states.get(self.problem.layers[i].name)
            if state is None or state.relu_offset is None:
                continue
            _, r, c, *_ = next(entry for entry in self._layers(self.initial) if entry[0] == i)
            offset = self.expand(state.relu_offset, 2).to(c)
            g, tau = self._crown_choice(r, c)
            g, tau = g + offset[..., 0], (tau + offset[..., 1]).clamp_min(0)
            og, ot, _ = self.unpack(self.initial, i)
            og.copy_(torch.where(r['real'], g / _safe(r['g_scale']), torch.zeros_like(g)))
            ot.copy_(torch.where(r['real'], tau / _safe(r['tau_scale']), torch.zeros_like(tau)))

    def expand(self, tensor, tail):
        return self.general.expand(tensor, tail)

    # -- the data of the layers --------------------------------------------
    def _intercepts(self, i):
        """Return `U, L, Q0, q` of layer i from its stored constraints, [rows, n].

        A line with slope P and intercept Q at the anchor `a` is
        `y <= P z + Q + sigma(a) - P a`.
        """
        d = self.data[i]
        anchor = self.expand(self.problem.layers[i].constraints.quadratic_bounds.anchor, 2)[..., 0]
        value = d['anchor_value']
        p = d['P_upper'][..., 0]
        return (d['Q_upper'][..., -1] + value,
                d['Q_lower'][..., -1] + value,
                d['Q_lower'][..., 0] + value - d['P_lower'][..., 0] * anchor,
                d['Q_upper'][..., 0] + value - p * anchor)

    def _without_upper_line(self, U, kind):
        if self.upper_line:
            return U
        return torch.where(kind == UNSTABLE, torch.full_like(U, self.no_upper_line), U)

    def _layer_data(self, i):
        d, layer = self.data[i], self.problem.layers[i]
        sectors = layer.constraints.sectors
        kind = kinds_of(self.expand(sectors.A_lower, 2)[..., 0],
                        self.expand(sectors.A_upper, 2)[..., 0])
        real = d['P_lower'][..., 0] == 1
        U, L, Q0, q = self._intercepts(i)
        units = d['d']
        ellipsoid = isinstance(layer.form, EllipsoidForm)
        mask = real & (units > 0)
        maskf = mask.to(units)
        if ellipsoid:
            lambda_unit = 0.1 * maskf / _safe(units).square()
            row_unit = 0.1 * maskf
        else:
            lambda_unit = d['Lambda_scale'][..., 0] * maskf
            row_unit = units.square() * lambda_unit
        realf = real.to(units)
        alpha = d['crown_weight']
        p = d['P_upper'][..., 0]
        return dict(
            kind=kind, real=real, mask=mask, U=self._without_upper_line(U, kind), L=L, Q0=Q0, q=q,
            p=p, zhat=d['zhat'], ellipsoid=ellipsoid, lambda_unit=lambda_unit, row_unit=row_unit,
            alpha=(p > 0.5).to(units) if alpha is None else alpha,
            g_scale=d['e_scale'][..., 0] * realf,
            tau_scale=d['Gamma_upper_scale'][..., 0] * realf,
            predicted=self._predicted(i))

    def _predicted(self, i):
        """Return `W_i v + b_i`, [rows, n]: v the centre of the input set (i = 0), else 0."""
        previous = self.nominal if i == 0 else torch.zeros_like(self.data[i - 1]['zhat'])
        return self.links[i].forward(previous)

    def _variable_layout(self):
        total = 0
        self.layout = []
        for r in self.relu:
            n = r['zhat'].shape[-1]
            layout = []
            for size in (n, n, 1 if r['ellipsoid'] else n):
                layout.append(slice(total, total + size))
                total += size
            self.layout.append(layout)
        self.eta_layout = []
        for d in self.data:
            size = d['eta_scale'].shape[-1]
            self.eta_layout.append(slice(total, total + size))
            total += size
        self.beta_layout = []
        for b in self.beta:
            size = b['loc'].shape[-1]
            self.beta_layout.append(slice(total, total + size))
            total += size
        return total

    def unpack(self, x, i):
        """Return `(g, tau, lambda or eta_1)` of layer i, views into x (scaled)."""
        return [x[:, sl] for sl in self.layout[i]]

    def beta_g(self, x, i):
        b = self.beta[i]
        if b['loc'].shape[-1] == 0:
            return 0
        value = b['coefficient'] * x[:, self.beta_layout[i]]
        return torch.zeros_like(self.data[i]['zhat']).scatter_add(-1, b['loc'], value)

    # -- the conversions -----------------------------------------------------
    def _from_general(self, xg, out):
        """Fill `out` from the variables `xg` of SplitBoundProblem and return it."""
        general = self.general
        for i, r in enumerate(self.relu):
            d = self.data[i]
            g = general.features(xg, i)[0] - general.beta_g(xg, i)
            lam, _, _, _, gu = general.unpack(xg, i)
            lam = lam[..., 0] * d['Lambda_scale'][..., 0]
            og, ot, ol = self.unpack(out, i)
            og.copy_(torch.where(r['real'], g / _safe(r['g_scale']), torch.zeros_like(g)))
            ot.copy_(torch.where(r['real'], gu[..., 0], torch.zeros_like(g)))
            row = d['d'].square() * lam * r['mask']
            if r['ellipsoid']:
                ol.copy_((row.amax(-1, keepdim=True) / 0.1).clamp_min(0))
            else:
                ol.copy_(torch.where(r['lambda_unit'] > 0, lam / _safe(r['lambda_unit']),
                                     torch.zeros_like(lam)))
        for i in range(len(self.relu)):
            out[:, self.eta_layout[i]] = xg[:, general.eta_layout[i]]
            out[:, self.beta_layout[i]] = xg[:, general.beta_layout[i]]
        return out

    def _layers(self, x, live=None):
        """Yield every layer from the output backwards, as the bound and the multipliers need it.

        Yields `(i, r, c, g, tau, lam, phi1, phi2, passed)`: the layer data `r`
        (`U, L, Q0, p, q` from the interval `live[i]` if given), `c` on its output, `g` and
        `tau` (the CROWN choice where `lambda = 0`), `lambda`, the two arguments of `phi`
        and the coefficient passed on (`g` with the split part).
        """
        c = self.c
        for i in reversed(range(len(self.relu))):
            r = dict(self.relu[i])
            if live is not None and live[i] is not None:
                lower, upper = (self.expand(v, 1) for v in live[i])
                r['U'], r['L'], r['Q0'], r['p'], r['q'] = interval_data(lower, upper)
                r['U'] = self._without_upper_line(r['U'], r['kind'])
            xg, xt, xl = self.unpack(x, i)
            lam = r['lambda_unit'] * xl
            crown, crown_tau = self._crown_choice(r, c)
            if self.relative:
                # A step of the variables moves g, tau by at most lambda d^2: a small lambda
                # keeps them near the CROWN choice, which also follows c.
                s = lam * self.data[i]['d'].square()
                g = torch.where(r['real'], crown + s * r['g_scale'] * xg, torch.zeros_like(xg))
                tau = torch.where(r['real'], (crown_tau + s * r['tau_scale'] * xt).clamp_min(0),
                                  torch.zeros_like(xt))
            else:
                g, tau = r['g_scale'] * xg, r['tau_scale'] * xt
            # At lambda = 0 the bound is finite only with phi = 0: the CROWN choice.
            zero = lam <= 0
            tau = torch.where(zero & r['real'], crown_tau, tau)
            if self.g_form == 'alpha-crown':
                unstable = r['kind'] == UNSTABLE
                moved = torch.where(zero, crown, g)
                chosen = torch.where((c >= 0) & unstable,
                                     torch.minimum(moved.clamp_min(0), c.clamp_min(0)), r['p'] * c)
                g = torch.where(r['real'], chosen, g)
                tau = torch.where(unstable, tau, torch.zeros_like(tau))
            else:
                g = torch.where(zero & r['real'], crown, g)
            phi2 = g + r['p'] * tau + lam * r['zhat']
            phi1 = c + tau - phi2
            passed = g + self.beta_g(x, i)
            yield i, r, c, g, tau, lam, phi1, phi2, passed
            if i:
                c = self.links[i].apply(passed)

    def bound(self, x, live=None):
        """Return the bound of `x`, `[rows]`, differentiable in `x` and `live`.

        Per layer, with `c` on its output, the bound adds

            (W_i v + b_i)^T g + h

        (`h` of the module docstring), plus the split terms, the rounding errors of the anchor
        values and the support function of the input set.
        """
        value = self.base_constant + 0
        for i, r, _, g, tau, lam, phi1, phi2, passed in self._layers(x, live):
            d = self.data[i]
            value = value + (r['predicted'] * g).sum(-1) - (r['q'] * tau).sum(-1)
            value = value + 0.5 * (lam * r['zhat'].square()).sum(-1)
            value = value - phi_term(phi1, phi2, lam, r['kind'], r['U'], r['L'], r['Q0']).sum(-1)
            xl = self.unpack(x, i)[2]
            row = r['row_unit'] * xl
            eta = x[:, self.eta_layout[i]]
            if d['eta_scale'].shape[-1]:
                row = row - (d['eta_m'] * eta[..., None]).sum(-2)
                value = value + (d['eta_h'] * eta).sum(-1)
            value = value - 0.5 * d['rows'].value(d['rows'].lift(row))
            b = self.beta[i]
            if b['loc'].shape[-1]:
                value = value + (b['coefficient'] * (r['predicted'].gather(-1, b['loc'])
                                                     - b['threshold'])
                                 * x[:, self.beta_layout[i]]).sum(-1)
            if i:
                incoming = self.links[i].apply(passed)
                value = value - (incoming.abs() * self.data[i - 1]['anchor_value_error']).sum(-1)
            else:
                value = value - self.root_support.support(self.links[0].apply(passed))
        return value

    def to_general(self, x):
        """Return the variables of SplitBoundProblem for x (see `general_multipliers`)."""
        general = self.general
        out = torch.zeros_like(general.initial)
        for i in range(len(self.relu)):
            out[:, general.eta_layout[i]] = x[:, self.eta_layout[i]]
            out[:, general.beta_layout[i]] = x[:, self.beta_layout[i]]
        for i, r, _, _, tau, lam, phi1, phi2, _ in self._layers(x):
            d = self.data[i]
            Omega, e, lower0, _, _ = general_multipliers(
                phi1, phi2, lam, r['kind'], r['U'], r['L'], r['Q0'])
            glam, ge, gomega, gl, gu = general.unpack(out, i)
            glam.copy_((lam / _safe(d['Lambda_scale'][..., 0]))[..., None])
            ge.copy_((e / _safe(d['e_scale'][..., 0]))[..., None])
            gomega.copy_((Omega / _safe(d['Omega_scale'][..., 0]))[..., None])
            gl[..., 0].copy_(lower0 / _safe(d['Gamma_lower_scale'][..., 0]))
            gu[..., 0].copy_(tau / _safe(d['Gamma_upper_scale'][..., 0]))
        return out

    def objective(self, x):
        """Return SplitBoundProblem.objective of the multipliers of x (`to_general`)."""
        return self.general.objective(self.to_general(x))

    def decode(self, x):
        """Return the multipliers of x (SplitBoundProblem.decode), with `relu_offset` if free."""
        states = self.general.decode(self.to_general(x))
        if self.g_form != 'free':
            return states
        with torch.no_grad():
            for i, r, c, g, tau, *_ in self._layers(x):
                crown_g, crown_tau = self._crown_choice(r, c)
                offset = torch.stack((g - crown_g, tau - crown_tau), -1)
                offset = torch.where(r['real'][..., None], offset, torch.zeros_like(offset))
                states[self.problem.layers[i].name].relu_offset = offset.reshape(
                    *self.leading, *offset.shape[1:]).detach()
        return states
