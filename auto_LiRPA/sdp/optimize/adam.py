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
"""Adam optimizer of SDP-CROWN (optimizer: adam), as in the original SDP-CROWN implementation.

`AdamBoundSession` has the interface of `split_pdhg.SplitBoundSession` and leaves its multipliers
on the nodes in the same way. ReLU layers are optimized in the coordinates of theorem/relu.py (g,
tau and lambda per neuron), other layers in the multipliers of theorem/general.py.
"""

import time
import weakref
from contextlib import contextmanager
from dataclasses import replace

import torch
import torch.nn.functional as F

from ..theorem import relu as relu_theorem
from ..theorem.relu import _safe
from .split_pdhg import SplitBoundProblem, SplitBoundResult
from ..problem import cast_problem
from ..settings import AdamSettings


def _softplus_inverse(value):
    """Return `softplus^-1(value)` for `value > 0`."""
    return value + torch.log(-torch.expm1(-value))


# ----------------------------------------------------------------------
# The problems
# ----------------------------------------------------------------------
class ReluAdamProblem(relu_theorem.ReluTheoremProblem):
    """ReLU layers in the coordinates of theorem.relu.ReluTheoremProblem, with Adam's parameters.

    `g` and `tau` are parameters themselves; from multipliers (a BaB child) they are the
    CROWN choice for their `c` plus `lambda d^2` times the parameters
    (`ReluTheoremProblem.relative`), so a step costs little where `lambda` is small and the
    child follows the change of `c`. `eta_1` in the ellipsoid form (`unit softplus(raw)`)
    and the ellipsoid multipliers (`R^2 softplus(raw)`) go through softplus in the unit of
    their scale. In the affine-image form
    `lambda_i = sum_k eta_k / d_{k,i}^2 + r_i` (on a ball `lambda_z + r_i`) with
    `r_i = exp(raw_i)`: this contains both
    the affine image alone (`eta = 0`) and the ellipsoid form (`r = 0`), and an `r_i` that
    does not earn its share of `||gamma(M)||` stays small, where a free `lambda_i` would leave
    noise in `M`. Every optimized `lambda` keeps `lambda_i d_i^2 >= min_lambda`
    (`project`), `d_i` the neuron's semi-axis: the floor costs about `min_lambda / 2`
    whatever the size of the layer's set. `log_l` `{layer: log l}` starts `log l` of
    affine-image layers instead of the states (a rebuilt problem).
    """

    # The first r_i of a fresh start, as a share of lambda_z.
    first_r = 0.1
    # The least lambda of a start in the alpha-CROWN form of g.
    alpha_start_lambda = 1e-2

    def __init__(self, general, g_form='free', upper_line=True, min_lambda=0.0, states=None,
                 relative=False, smoothing=0.0, log_l=None):
        super().__init__(general, g_form, upper_line, states)
        self.min_lambda, self.smoothing = min_lambda, smoothing
        # log l of the affine-image layers: a BaB child starts from the l of its parent.
        self._log_l_start, self._log_l = {}, {}
        for i, layer in enumerate(self.problem.layers):
            state = (states or {}).get(layer.name)
            if state is not None and state.log_l is not None:
                self._log_l_start[i] = self.expand(state.log_l, 1)
        if log_l is not None:
            self._log_l_start = {i: v.detach() for i, v in log_l.items()}
        if g_form == 'free' and relative:
            # From multipliers (a BaB child): Adam moves the offsets of g, tau from the CROWN
            # choice, scaled by lambda d^2, so a tiny lambda does not make its steps costly. A
            # fresh session moves g, tau themselves: they must travel far from the CROWN choice.
            self.initial = self.to_relative(self.initial)
            self.relative = True

    # -- the parameters of Adam ----------------------------------------------
    def parameters(self, x=None, fresh=False, least_lambda=1e-6, hold_image_form=False):
        """Create the leaf tensors of Adam for x, by group.

        Args:
            x: Starting point; defaults to `initial`.
            fresh: Start as the original code (`g = 0`, `tau = 0.1`, `lambda = 0.1`,
                ellipsoid multipliers `R^2 softplus(-10)`) instead of from x.
            least_lambda: Least starting `lambda` (or `eta_1`), in the unit of its row.
            hold_image_form: Keep `lambda`, `eta` and `log l` of the layers in the
                affine-image form fixed; `log l` starts from the states, else at `l = 1`.

        Returns:
            `{'direct', 'softplus', 'log', 'beta', 'log_l'}` lists of leaves.
        """
        x = self.initial if x is None else x
        if self.g_form == 'alpha-crown':
            # As the recursive mode: from the CROWN multipliers with a small lambda.
            fresh, least_lambda = False, max(least_lambda, self.alpha_start_lambda)
        groups = dict(direct=[], softplus=[], log=[], beta=[], log_l=[])
        self._parts, self._log_l = [], {}
        for i, r in enumerate(self.relu):
            xg, xt, xl = self.unpack(x, i)
            # level = unit softplus(raw), eta_1 in units of the largest u^2 of its row: a step
            # of raw scales it whatever the size of the intervals.
            unit = (_safe((r['row_unit'] / _safe(r['lambda_unit'])).amax(-1, keepdim=True))
                    if r['ellipsoid'] else torch.ones_like(xl[..., :1]))
            if fresh:
                # Relative form: g, tau at the CROWN choice; else g = 0, tau = 0.1.
                g = torch.zeros_like(xg)
                tau = torch.zeros_like(xt) if self.relative else 0.1 * r['real'].to(xt)
                level = torch.full_like(xl, 0.1) * unit
            else:
                g, tau = r['g_scale'] * xg, r['tau_scale'] * xt
                level = 0.1 * xl if r['ellipsoid'] else r['lambda_unit'] * xl
            if r['ellipsoid']:
                raw = _softplus_inverse((level / unit).clamp_min(least_lambda))
            elif fresh or self._no_lambda_yet(x, i):
                # Every neuron at lambda_z: its share comes through the first ellipsoid below.
                raw = torch.full_like(xl, least_lambda * self.first_r).log()
            else:
                raw = (level - self._covered(x, i) / _safe(self.data[i]['d'].square())
                       ).clamp_min(1e-12).log()
            leaves = [v.detach().clone().requires_grad_() for v in (g, tau, raw)]
            groups['direct'] += leaves[:2]
            if r['ellipsoid']:
                groups['softplus'].append(leaves[2])
            elif hold_image_form:
                leaves[2].requires_grad_(False)
            else:
                groups['log'].append(leaves[2])
            if not r['ellipsoid']:
                # Held, the term ||gamma(M)|| of the layer is one number (rows.GramRows).
                rows = self.data[i]['rows']
                rows.fixed = bool(hold_image_form)
                learn = rows.image.learn_scale and not hold_image_form
                start = self._log_l_start.get(i)
                log_l = None
                if learn or start is not None:
                    log_l = (xl.new_zeros(xl.shape[0], rows.image.gram.n_in) if start is None
                                 else start.to(xl).detach().clone()).requires_grad_(learn)
                    self._log_l[i] = log_l
                    if learn:
                        groups['log_l'].append(log_l)
                rows.attach(log_l, self.smoothing)
            self._parts.append(('relu', i, leaves + [unit]))
        for i, d in enumerate(self.data):
            if d['eta_scale'].shape[-1]:
                eta = x[:, self.eta_layout[i]] * d['eta_scale']
                radius = self._eta_radius(i)
                start = (torch.full_like(eta, -10.0) if fresh
                         else _softplus_inverse((eta / radius).clamp_min(1e-12)))
                if not self.relu[i]['ellipsoid'] and (fresh or self._no_lambda_yet(x, i)):
                    # The first ellipsoid starts as eta_1 of the ellipsoid form.
                    first = max(least_lambda, 0.1) if fresh else least_lambda
                    start = start.clone()
                    start[:, 0] = _softplus_inverse(torch.full_like(eta[:, 0], first))
                leaf = start.detach().clone().requires_grad_()
                if hold_image_form and not self.relu[i]['ellipsoid']:
                    leaf.requires_grad_(False)
                else:
                    groups['softplus'].append(leaf)
                self._parts.append(('eta', i, [leaf, radius]))
            b = self.beta[i]
            if b['loc'].shape[-1]:
                leaf = (x[:, self.beta_layout[i]] * b['scale']).detach().clone().requires_grad_()
                groups['beta'].append(leaf)
                self._parts.append(('beta', i, [leaf]))
        self._groups = groups
        with torch.no_grad():
            self.project()
        return groups

    def _covered(self, x, i):
        """Return `sum_k eta_k u^2 / d_k^2` of layer i at x, [rows, n]."""
        d = self.data[i]
        if not d['eta_scale'].shape[-1]:
            return torch.zeros_like(d['d'])
        return (d['eta_m'] * x[:, self.eta_layout[i], None]).sum(-2)

    def _no_lambda_yet(self, x, i):
        """Return whether x has no lambda on layer i (the CROWN start of a fresh session)."""
        return not bool((self.unpack(x, i)[2] > 0).any())

    def leaves(self):
        """Return the parameters in the order of the groups of `parameters`."""
        return [v for group in self._groups.values() for v in group]

    def log_l_leaves(self):
        """Return the learned `log l` (group 'log_l' of `parameters`)."""
        return list(self._groups['log_l'])

    def log_l(self):
        """Return `{layer: log l}` of the affine-image layers with an `l`, learned or held."""
        return self._log_l

    def adopt(self, other):
        """Take over the parameters of `other`, a problem of the same shape."""
        self._parts, self._groups, self._log_l = other._parts, other._groups, other._log_l
        for i, log_l in self._log_l.items():
            self.data[i]['rows'].attach(log_l, self.smoothing)

    def decode(self, x):
        """Return the multipliers of x (ReluTheoremProblem.decode) with each layer's `log_l`."""
        states = super().decode(x)
        for i, log_l in self._log_l.items():
            states[self.problem.layers[i].name].log_l = log_l.detach().reshape(
                *self.leading, log_l.shape[-1]).clone()
        return states

    def _eta_radius(self, i):
        """Return `R^2` of the free ellipsoid multipliers of layer i, [rows, k'].

        `R^2` is the largest squared semi-axis.
        """
        layer = self.problem.layers[i]
        d = self.expand(layer.domain.d[..., layer.form.first_free:, :], 2)
        return d.square().amax(-1).clamp_min(1e-12)

    def point(self):
        """Return x of the current parameters (differentiable)."""
        pieces = {}

        def put(sl, value):
            pieces[sl.start, sl.stop] = value

        etas = self._eta_values()
        for kind, i, leaves in self._parts:
            if kind == 'relu':
                r = self.relu[i]
                g, tau, raw, unit = leaves
                if r['ellipsoid']:
                    level = unit * F.softplus(raw)
                else:
                    level = raw.exp() + self._eta_lambda(etas, i)
                put(self.layout[i][0], torch.where(r['real'], g / _safe(r['g_scale']), 0 * g))
                put(self.layout[i][1], torch.where(r['real'], tau / _safe(r['tau_scale']), 0 * tau))
                put(self.layout[i][2], level / 0.1 if r['ellipsoid'] else
                    torch.where(r['lambda_unit'] > 0, level / _safe(r['lambda_unit']), 0 * level))
            elif kind == 'eta':
                leaf, radius = leaves
                put(self.eta_layout[i], radius * F.softplus(leaf) / self.data[i]['eta_scale'])
            else:
                put(self.beta_layout[i], leaves[0] / self.beta[i]['scale'])
        # Every position of x belongs to one piece (the layout covers x).
        return torch.cat([pieces[key] for key in sorted(pieces)], -1)

    def _eta_values(self):
        """Return `eta` of the current parameters in the units of x, `{layer: [rows, k']}`."""
        return {i: leaves[1] * F.softplus(leaves[0]) / self.data[i]['eta_scale']
                for kind, i, leaves in self._parts if kind == 'eta'}

    def _eta_lambda(self, etas, i):
        """Return `sum_k eta_k / d_k^2` of layer i (affine-image form), `[rows, n]`."""
        d = self.data[i]
        if i not in etas:
            return torch.zeros_like(d['d'])
        return (d['eta_m'] * etas[i][..., None]).sum(-2) / _safe(d['d'].square())

    def project(self):
        """Project onto `tau, beta >= 0` and `lambda_i d_i^2 >= min_lambda`.

        The floor on lambda applies to every neuron whose `lambda` is optimized (not held in a
        child domain); `d_i` is its semi-axis in the first ellipsoid.
        """
        etas = self._eta_values()
        for log_l in self._groups.get('log_l', ()):
            # Only the ratios of l count: its largest entry stays at 1.
            log_l.sub_(log_l.amax(-1, keepdim=True))
        for kind, i, leaves in self._parts:
            if kind == 'beta':
                leaves[0].clamp_min_(0)
            if kind != 'relu':
                continue
            if not self.relative:
                # The relative form clamps tau itself (theorem.relu._layers).
                leaves[1].clamp_min_(0)
            raw, unit = leaves[2], leaves[3]
            if self.min_lambda <= 0 or not raw.requires_grad:
                continue
            if self.relu[i]['ellipsoid']:
                # lambda_j d_j^2 = unit softplus(raw), one level [rows, 1] for the layer.
                need = self.min_lambda / unit
                floor = _softplus_inverse(need.clamp_min(1e-30))
            else:
                # lambda_i = exp(raw_i) + sum_k eta_k / d_k,i^2 >= min_lambda / d_i^2.
                d = self.data[i]['d']
                least = torch.where(d > 0, self.min_lambda / _safe(d.square()),
                                    torch.zeros_like(d))
                need = least - self._eta_lambda(etas, i)
                floor = need.clamp_min(1e-30).log()
            raw.data = torch.where(need > 0, torch.maximum(raw.data, floor), raw.data)


class GeneralProblem:
    """Any other problem: Adam on the scaled multipliers of SplitBoundProblem (theorem/general.py).

    `Lambda` goes through softplus; `Gamma`, ellipsoid and split multipliers are clamped at
    zero. The bound is SplitBoundProblem.objective.
    """

    # Only ReLU layers have the relative form of g, tau (ReluTheoremProblem).
    relative = False

    def __init__(self, problem, coefficient, states=None):
        self.general = general = SplitBoundProblem(problem, coefficient, states, matrix_dual=False)
        for name in ('coefficient', 'leading', 'rows', 'data', 'initial', 'decode', 'objective'):
            setattr(self, name, getattr(general, name))
        self.problem = problem

    def expand(self, tensor, tail):
        return self.general.expand(tensor, tail)

    def bound(self, x, live=None):
        return self.general.objective(x)

    def parameters(self, x=None, fresh=False, least_lambda=None, hold_image_form=False):
        """Create the parameters; the options do not apply, the start is x."""
        x = self.initial if x is None else x
        g = self.general
        lam = torch.zeros(x.shape[-1], dtype=torch.bool, device=x.device)
        clamp = torch.zeros_like(lam)
        for i in range(len(self.data)):
            sl_lam, _, _, sl_l, sl_u = (sl for sl, _ in g.layout[i])
            lam[sl_lam] = True
            clamp[sl_l] = clamp[sl_u] = True
        for sl in g.eta_layout + g.beta_layout:
            clamp[sl] = True
        self.lam_mask, self.clamp_mask = lam, clamp
        # Start from x (the CROWN start or the states); a larger starting
        # Lambda works worse.
        raw = torch.where(lam, _softplus_inverse(x.clamp_min(1e-6)), x)
        self.raw = raw.detach().clone().requires_grad_()
        return dict(direct=[self.raw], softplus=[], log=[], beta=[])

    def leaves(self):
        return [self.raw]

    def log_l_leaves(self):
        """Return no leaves: there is no `l` of `M` (the affine image needs ReLU layers)."""
        return []

    def log_l(self):
        return {}

    def adopt(self, other):
        self.raw, self.lam_mask, self.clamp_mask = other.raw, other.lam_mask, other.clamp_mask

    def point(self):
        return torch.where(self.lam_mask, F.softplus(self.raw), self.raw)

    def project(self):
        self.raw.data = torch.where(self.clamp_mask, self.raw.data.clamp_min(0), self.raw.data)


def adam_problem(problem, coefficient, states=None, tuning=None, relative=False, log_l=None):
    """Build the problem of an Adam session: ReLU in the variables of the theorem, else general.

    `relative` (a BaB child) makes g, tau relative to the CROWN choice; `log_l` is the start
    of `log l` (ReluAdamProblem).
    """
    tuning = tuning or AdamSettings()
    if all(relu_theorem.relu_standard_layer(layer) for layer in problem.layers):
        return ReluAdamProblem(SplitBoundProblem(problem, coefficient, states, matrix_dual=False),
                               tuning.g_form, tuning.relu_upper_line, tuning.min_lambda, states,
                               relative, tuning.row_smoothing, log_l)
    return GeneralProblem(problem, coefficient, states)


def _optimizer(groups, settings):
    """Create Adam on the parameter groups with their learning rates, and its plateau schedule."""
    lr = dict(direct=settings.lr, softplus=settings.lr_softplus, log=settings.lr_log,
              beta=settings.lr_beta, log_l=settings.lr_scale)
    parameters = [dict(params=v, lr=lr[k]) for k, v in groups.items() if v]
    optimizer = torch.optim.Adam(parameters)
    return optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=settings.lr_patience, factor=settings.lr_factor,
        min_lr=settings.min_lr)


# ----------------------------------------------------------------------
# The session
# ----------------------------------------------------------------------
class AdamBoundSession:
    """Adam on the bound of the final objective, with the interface of `SplitBoundSession`.

    `AdamBoundSession(problem, coefficient, states)` optimizes one problem: the final objective
    on fixed intermediate bounds, or one job of the sweep of solve.py (`warm`: the parameters a
    recursive session left). `AdamBoundSession.recursive(solver)` optimizes the multipliers of
    all layers together for the final bound, as the original code. The best parameters are kept
    per row, and per batch element in the recursive mode (as alpha-CROWN).

    In a child domain the `lambda` and `eta` of the affine-image form stay as the root left
    them: the term `||gamma(M)||` is then a number, not a computation per step.
    """

    # Steps and base learning rates of the ramp; a session from multipliers sets them (__init__).
    ramp = (0, ())

    @torch.no_grad()
    def __init__(self, problem, coefficient, states=None, *, warm=None, fresh=None, adam=None,
                 **_):
        self.started = time.monotonic()
        self.tuning = adam or AdamSettings()
        problem, coefficient, states = cast_problem(problem, coefficient, states or {},
                                                    torch.float32)
        if fresh is None:
            fresh = not states
        # A BaB child (from multipliers, not a job of the sweep) moves g, tau relative to the
        # CROWN choice.
        self.split = adam_problem(problem, coefficient, states, self.tuning,
                                  relative=bool(states) and warm is None)
        self.parts, self.batch = [], None
        self.groups = self.split.parameters(fresh=fresh and warm is None,
                                            hold_image_form=bool(states) and warm is None)
        if warm is not None:
            self.load(warm)
        self._begin()
        # A start from multipliers (a BaB child) raises its learning rates over the first steps:
        # Adam's first step moves every g by its learning rate, which costs ~1/lambda where
        # lambda is small.
        self.ramp = (self.tuning.child_warmup if states and warm is None else 0,
                     [group['lr'] for group in self.optimizer.param_groups])
        # From multipliers: the CROWN start where its bound is higher.
        cold = (self.split.initial if not states
                else adam_problem(self.split.problem, self.split.coefficient,
                                   tuning=self.tuning).initial)
        if self.split.relative:
            cold = self.split.to_relative(cold)
        value = self.split.bound(cold)
        improve = value > self.best
        self.bestx[improve] = cold[improve]
        self.best = torch.maximum(value, self.best)
        # Split-PDHG settings that some callers read.
        self.balance, self.history, self.block, self.acceleration_interval = 1.0, 0, 1, 1
        self.dual_warm_started = False

    @classmethod
    @torch.no_grad()
    def recursive(cls, solver):
        """Create the session of a recursive call: the jobs of `solver` and its final objective.

        Every step bounds the intermediate layers with their own parameters and the final objective
        on those intervals. These bounds are not reported: solve.py evaluates the parameters left
        by `hand_over` layer by layer.
        """
        self = cls.__new__(cls)
        self.started = time.monotonic()
        # A weak reference: the solver owns this session (solver.joint), and a cycle would keep
        # every problem of the call on the GPU until Python's cycle collector runs.
        self.solver = weakref.proxy(solver)
        self.tuning = solver.settings.adam
        self.names = [layer.name for layer in solver.problem.layers]
        self.reference = {name: tuple(v.detach().clone() for v in solver.intervals[name])
                          for name in self.names}
        self.batch = self.reference[self.names[0]][0].shape[0]
        self.depths = sorted({job['depth'] for job in solver.jobs})
        self.jobs = self._plan()
        self._build(self.reference)
        # ReLU layers follow the intervals through their chords
        # (theorem.relu.interval_data); a layer of any other activation only
        # through the refreshes, so the widths of its intervals enter the loss.
        self.theorem = all(isinstance(part['split'], ReluAdamProblem)
                           for part in self.parts) and isinstance(self.split, ReluAdamProblem)
        weight = self.tuning.width_weight
        self.width_weight = (0.0 if self.theorem else 1.0) if weight is None else weight
        groups = dict(direct=[], softplus=[], log=[], beta=[], log_l=[])
        for split in self._splits():
            for key, leaves in split.parameters(least_lambda=self.tuning.joint_lambda).items():
                groups[key] += leaves
        self.groups = groups
        self._begin()
        return self

    def _splits(self):
        """Return the problems of the session: the parts, then the final objective."""
        return [part['split'] for part in self.parts] + [self.split]

    @torch.no_grad()
    def _begin(self):
        """Create the optimizer and record the start as the best so far."""
        self.optimizer, self.scheduler = _optimizer(self.groups, self.tuning)
        self.step, self.stale = 0, 0
        value, x, _ = self.evaluate()
        self.best, self.bestx = value.detach().clone(), x.detach().clone()
        self.best_leaves = [[v.detach().clone() for v in split.leaves()]
                            for split in self._splits()] if self.parts else None
        # A single problem keeps its learned log l with the best point (parts keep all leaves).
        self.best_log_l = [] if self.parts else [v.detach().clone()
                                                 for v in self.split.log_l_leaves()]

    @contextmanager
    def _at_best_log_l(self):
        """Put the learned `log l` of the best point in place during the body (one problem)."""
        leaves = [] if self.parts else self.split.log_l_leaves()
        current = [v.detach().clone() for v in leaves]
        with torch.no_grad():
            for leaf, best in zip(leaves, self.best_log_l):
                leaf.copy_(best)
        try:
            yield
        finally:
            with torch.no_grad():
                for leaf, value in zip(leaves, current):
                    leaf.copy_(value)

    # -- the recursive mode: its problems ---------------------------------------
    @torch.no_grad()
    def _plan(self):
        """Return the rows of the jobs of solve.py that the session bounds.

        ReLU layers: the neurons unstable in the reference on any batch element (patches: the
        pixels with an unstable channel). This is decided once; the intervals of the loop stay
        inside the reference, so the other neurons stay stable. Other layers: all neurons.

        Returns:
            A list of `{'job', 'ids' | 'pixels', 'rows'}`; `rows` [k] index the
            objective-major rows of the job, `(objective, batch)` or
            `(objective, pixel, batch)`.
        """
        solver, jobs = self.solver, []
        for job in solver.jobs:
            depth = job['depth']
            lower, upper = self.reference[self.names[depth]]
            batch, device = lower.shape[0], lower.device
            if relu_theorem.relu_standard_layer(solver.problem.layers[depth]):
                open_ = ((lower < 0) & (upper > 0)).any(0)
            else:
                open_ = torch.ones_like(lower[0], dtype=torch.bool)
            if 'pixels' in job:
                count = solver.patch_plans[depth].pixels
                pixels = torch.as_tensor(job['pixels'], device=device)
                keep = open_.reshape(-1, count)[:, pixels].any(0).nonzero().flatten()
                if not keep.numel():
                    continue
                objectives = torch.arange(2 * (open_.numel() // count), device=device)
                rows = ((objectives[:, None, None] * len(job['pixels']) + keep[None, :, None])
                        * batch + torch.arange(batch, device=device)).flatten()
                jobs.append(dict(job=job, pixels=[job['pixels'][k] for k in keep.tolist()],
                                 rows=rows))
            else:
                ids = torch.as_tensor(job['ids'], device=device)
                keep = open_[ids % lower.shape[-1]].nonzero().flatten()
                if not keep.numel():
                    continue
                rows = (keep[:, None] * batch + torch.arange(batch, device=device)).flatten()
                jobs.append(dict(job=job, ids=[job['ids'][k] for k in keep.tolist()], rows=rows))
        return jobs

    @torch.no_grad()
    def _build(self, intervals):
        """Build the problems of the jobs and of the final objective on `intervals`.

        A rebuilt problem takes over the parameters of the one it replaces.
        """
        solver = self.solver
        saved = solver.intervals
        solver.intervals = {**saved, **{n: tuple(v.detach() for v in intervals[n])
                                        for n in self.names}}
        # The layer caches of the solver were built on other intervals.
        solver.rebuilt, solver.patch_layers = (None, ()), (None, ())
        old = getattr(self, 'parts', None)
        try:
            parts = []
            for entry in self.jobs:
                depth = entry['job']['depth']
                if 'pixels' in entry:
                    problem, c, job_patches = solver.patch_problem(depth, entry['pixels'])
                else:
                    problem, c = solver.job_problem(depth, entry['ids'])
                    problem = replace(problem, layers=tuple(
                        solver.tighten(layer) for layer in problem.layers))
                    job_patches = None
                problem, c, _ = cast_problem(problem, c, {}, torch.float32)
                parts.append(dict(entry=entry, split=adam_problem(problem, c, tuning=self.tuning),
                                  job_patches=job_patches))
            if solver.rebuild:
                spec = solver.coefficient.shape[0]
                layers = tuple(solver.assembler.layer(k, solver.intervals, spec,
                                                      start=solver.final_name,
                                                      plane_count=solver.extra_planes)
                               for k in range(len(self.names)))
            else:
                layers = tuple(solver.tighten(layer) for layer in solver.problem.layers)
            final, coefficient, _ = cast_problem(replace(solver.problem, layers=layers),
                                                 solver.coefficient, {}, torch.float32)
            final = adam_problem(final, coefficient, tuning=self.tuning)
        finally:
            solver.intervals = saved
            solver.rebuilt, solver.patch_layers = (None, ()), (None, ())
        if old:
            for part, previous in zip(parts, old):
                part['split'].adopt(previous['split'])
            final.adopt(self.split)
        self.parts, self.split = parts, final

    # -- one evaluation ------------------------------------------------------------
    def _live(self):
        """Return the intervals of every layer from the parameters, `{name: (lower, upper)}`.

        Each bound is [batch, n].
        """
        intervals = dict(self.reference)
        by_depth = {}
        for part in self.parts:
            by_depth.setdefault(part['entry']['job']['depth'], []).append(part)
        for depth in self.depths:
            if depth not in by_depth:
                continue    # every neuron stable: the reference interval
            name = self.names[depth]
            reference = self.reference[name]
            width = reference[0].shape[-1]
            lows, low_index, ups, up_index = [], [], [], []
            for part in by_depth[depth]:
                split, job, job_patches = part['split'], part['entry'], part['job_patches']
                if job_patches is None:
                    live = [intervals[n] for n in self.names[:depth]]
                else:
                    live = [tuple(job_patches.cut(v[None], j)[0] for v in intervals[n])
                            for j, n in enumerate(self.names[:depth])]
                value = split.bound(split.point(), live)
                if job_patches is None:
                    if 'ids' not in part:
                        part['ids'] = torch.as_tensor(job['ids'], device=value.device)
                    ids = part['ids']
                    value = value.reshape(len(job['ids']), -1)
                    lower = ids < width
                    lows.append(value[lower])
                    low_index.append(ids[lower])
                    ups.append(-value[~lower])
                    up_index.append(ids[~lower] - width)
                else:
                    channels = split.coefficient.shape[0] // 2
                    if 'pixels' not in part:
                        part['pixels'] = torch.as_tensor(job['pixels'], device=value.device)
                    pixels = part['pixels']
                    # (objective, pixel, batch) -> (objective, batch, pixel)
                    value = value.reshape(2 * channels, len(job['pixels']), -1).transpose(1, 2)
                    plane = self.solver.patch_plans[depth].pixels
                    neurons = (torch.arange(channels, device=value.device)[:, None] * plane
                               + pixels[None, :])
                    lows.append(value[:channels].transpose(0, 1).reshape(value.shape[1], -1).t())
                    low_index.append(neurons.reshape(-1))
                    ups.append(-value[channels:].transpose(0, 1).reshape(value.shape[1], -1).t())
                    up_index.append(neurons.reshape(-1))
            lower = self._place(torch.cat(lows), torch.cat(low_index), reference[0])
            upper = self._place(torch.cat(ups), torch.cat(up_index), reference[1])
            # The tighter of the new and the starting interval; the gradient
            # passes through the new one (as alpha-CROWN with reference bounds).
            lower = torch.maximum(reference[0], lower).detach() - lower.detach() + lower
            upper = torch.minimum(reference[1], upper).detach() - upper.detach() + upper
            intervals[name] = (lower, upper)
            # Every step certifies its intervals: as alpha-CROWN, the best per neuron so far
            # stays, with a margin for the rounding of the steps, which is not tracked.
            with torch.no_grad():
                margin = self.tuning.interval_margin
                self.reference[name] = (
                    torch.maximum(reference[0], lower - margin * (1 + lower.abs())),
                    torch.minimum(reference[1], upper + margin * (1 + upper.abs())))
        return intervals

    @staticmethod
    def _place(values, index, like):
        """Return `like` [batch, n] with the rows `values` [k, batch] at neurons `index`."""
        return like.t().to(values.dtype).index_copy(0, index, values).t()

    def evaluate(self):
        """Evaluate the current parameters.

        Returns:
            `(bound, x, intervals)`: the bound of every row of the final objective [rows], its
            point x, and (recursive mode) the intervals of the layers.
        """
        x = self.split.point()
        if not self.parts:
            return self.split.bound(x), x, None
        intervals = self._live()
        return self.split.bound(x, [intervals[n] for n in self.names]), x, intervals

    def width(self, intervals):
        """Return the total width of the intervals of the intermediate layers (the jobs)."""
        return sum((intervals[self.names[d]][1] - intervals[self.names[d]][0]).sum()
                   for d in self.depths)

    # -- the loop --------------------------------------------------------------
    @torch.no_grad()
    def _keep_best(self, value, x, force=False):
        """Keep the parameters where the bound improved (all of them with `force`)."""
        if self.parts:
            gained, before = self._progress(value), self._progress(self.best)
            element = force | (torch.isfinite(gained) & (gained > before))
            improve = element.repeat(value.numel() // self.batch)
        else:
            improve = force | (torch.isfinite(value) & (value > self.best))
        if not bool(improve.any()):
            return False
        self.bestx = torch.where(improve[:, None], x, self.bestx)
        self.best = torch.where(improve, value, self.best)
        if self.parts:
            for split, kept in zip(self._splits(), self.best_leaves):
                for leaf, best in zip(split.leaves(), kept):
                    rows = element[torch.arange(leaf.shape[0], device=leaf.device) % self.batch]
                    best[rows] = leaf.detach()[rows]
        else:
            for leaf, best in zip(self.split.log_l_leaves(), self.best_log_l):
                best[improve] = leaf.detach()[improve]
        return True

    def _progress(self, value):
        """Return the score that compares two points of the recursive mode, `[batch]`.

        The score is mostly the objectives below zero, which are what is left to verify.
        """
        rows = value.reshape(-1, self.batch)
        return rows.clamp_max(0).sum(0) + 1e-3 * rows.sum(0)

    def _stopped(self, value):
        """Return whether every row clears the verifier's stop criterion by the stop margin.

        The margin is there because the in-loop bounds of the recursive mode are not the evaluated
        ones.
        """
        solver = self.solver
        stop = solver.opts.get('stop_criterion_func')
        if not callable(stop) or solver.bound_side != 'lower':
            return False
        screened = value - self.tuning.stop_margin * (1 + value.abs())
        done = stop(screened.reshape(self.split.leading).transpose(0, 1).to(solver.C))
        return isinstance(done, (bool, torch.Tensor)) and bool(torch.as_tensor(done).all())

    def advance(self, iterations, *, check_every=100, max_time=float('inf'),
                return_result=True, stop_when=None):
        """Run `iterations` Adam iterations, as the loop of alpha-CROWN (optimized_bounds).

        The loss is minus the sum of the bounds. The loop stops once every row meets the stop
        criterion of the verifier (`stop_when` every `check_every` iterations; recursive:
        `_stopped`), after `early_stop_patience` steps without improvement, or at
        `max_time`. In the recursive mode the problems of non-ReLU layers are rebuilt on the
        current intervals every `refresh_interval` steps (settings.AdamSettings).
        """
        started = time.monotonic()
        for _ in range(int(iterations)):
            if (self.parts and not self.theorem and self.step
                    and self.step % self.tuning.refresh_interval == 0):
                with torch.no_grad():
                    _, _, intervals = self.evaluate()
                self._build(intervals)
            with torch.enable_grad():
                value, x, intervals = self.evaluate()
                loss = -value.sum()
                if self.parts and self.width_weight:
                    loss = loss + self.width_weight * self.width(intervals)
            value, x = value.detach(), x.detach()
            self.stale = 0 if self._keep_best(value, x) else self.stale + 1
            if self.parts:
                if self._stopped(value):
                    self._keep_best(value, x, force=True)
                    self.step += 1
                    break
            elif (stop_when is not None and (self.step + 1) % check_every == 0
                  and stop_when(self)):
                self.step += 1
                break
            if (self.stale >= self.tuning.early_stop_patience
                    or time.monotonic() - started > max_time):
                break
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            steps, base = self.ramp
            if self.step < steps:
                for group, lr in zip(self.optimizer.param_groups, base):
                    group['lr'] = lr * (self.step + 1) / steps
            self.optimizer.step()
            with torch.no_grad():
                for split in self._splits():
                    split.project()
                self.scheduler.step(float(loss))
            self.step += 1
        return self.result() if return_result else None

    # -- results ---------------------------------------------------------------
    @torch.no_grad()
    def _states(self):
        """Return the multipliers of the best point (as SplitBoundSession._states)."""
        with self._at_best_log_l():
            return self.split.decode(self.bestx)

    @torch.no_grad()
    def result(self):
        """Return the best point of the final objective (as SplitBoundSession.result).

        The result holds its multipliers and their objective.
        """
        with self._at_best_log_l():
            return SplitBoundResult(
                self.split.objective(self.bestx).reshape(self.split.leading).clone(),
                self._states(), self.step, time.monotonic() - self.started)

    def hand_over(self):
        """Leave the best parameters for the sweep of solve.py (recursive mode).

        Each job bounded here gets those of its rows (`job['warm']`), the final objective
        `final_warm`.
        """
        for job in self.solver.jobs:
            job['warm'] = None      # not bounded here: from the CROWN start
        for part, values in zip(self.parts, self.best_leaves):
            part['entry']['job']['warm'] = dict(values=values, rows=part['entry']['rows'])
        self.final_warm = self.best_leaves[-1]
        self.solver.intervals.update(self.reference)
        self.record = dict(steps=self.step, seconds=time.monotonic() - self.started,
                           minimum=float(self.best.min()),
                           rows=sum(len(part['entry']['rows']) for part in self.parts))

    def snapshot(self):
        """Return the parameters, detached (`warm` of a later session)."""
        return [v.detach().clone() for group in self.groups.values() for v in group]

    @torch.no_grad()
    def load(self, values):
        """Load the parameters `values`.

        `values` is a `snapshot`, or `{'values', 'rows'}`: the parameters of some rows
        only (`hand_over`), `rows` [k] of this problem.
        """
        leaves = [v for group in self.groups.values() for v in group]
        rows = None
        if isinstance(values, dict):
            values, rows = values['values'], values['rows']
        if rows is None:
            ok = len(leaves) == len(values) and all(
                a.shape == b.shape for a, b in zip(leaves, values))
        else:
            ok = len(leaves) == len(values) and all(
                a.shape[1:] == b.shape[1:] and b.shape[0] == rows.numel()
                for a, b in zip(leaves, values))
        if not ok:
            raise ValueError('An Adam warm start must have the shapes of the session.')
        for leaf, value in zip(leaves, values):
            if rows is None:
                leaf.copy_(value.to(leaf))
            else:
                leaf[rows.to(leaf.device)] = value.to(leaf)

    def set_balance(self, balance):
        """Do nothing: Adam has no primal/dual balance."""

    # -- changes of the problem (one problem only) -----------------------------
    @torch.no_grad()
    def _rebuild(self, problem):
        """Continue on a changed problem of the same shape (new intercepts or ellipsoids).

        The best point so far stays the best where it still is on the new problem (its multipliers
        are valid there too); otherwise a session that has not moved would lose its CROWN start.
        """
        values, before = self.snapshot(), self.bestx
        steps, started = self.step, self.started
        # The l of M comes along, also where it is held (it came from the states).
        split = adam_problem(*cast_problem(problem, self.split.coefficient, {}, torch.float32)[:2],
                             tuning=self.tuning, relative=self.split.relative,
                             log_l=self.split.log_l())
        groups = split.parameters()
        leaves = [v for group in groups.values() for v in group]
        if len(leaves) == len(values) and all(a.shape == b.shape for a, b in zip(leaves, values)):
            for leaf, value in zip(leaves, values):
                leaf.copy_(value)
        self.split, self.groups = split, groups
        self._begin()
        value = self.split.bound(before)
        improve = value > self.best
        self.bestx[improve] = before[improve]
        self.best = torch.maximum(value, self.best)
        self.step, self.started = steps, started

    def refresh_intercepts(self, bounds):
        """Replace the intercepts of the quadratic bounds (as in SplitBoundSession)."""
        layers = []
        for layer in self.split.problem.layers:
            new = bounds[layer.name]
            if hasattr(new, 'Q_lower'):
                quadratic_bounds = new
            else:
                quadratic_bounds = layer.constraints.quadratic_bounds._replace(
                    Q_lower=new[0], Q_upper=new[1])
            layers.append(layer.with_quadratic_bounds(quadratic_bounds))
        self._rebuild(replace(self.split.problem, layers=tuple(layers)))

    # The attributes `_rebuild` replaces (`step` and `started` it keeps itself).
    _rebuilt_state = ('split', 'groups', 'optimizer', 'scheduler', 'stale', 'best', 'bestx',
                      'best_leaves', 'best_log_l')

    def refresh_geometry(self, d, *, require_improvement=True, rescale_eta=False):
        """Replace the ellipsoids of some layers (as SplitBoundSession.refresh_geometry).

        Args:
            d: {layer name: [*leading, k, n]}, all k ellipsoids of the layer.
            require_improvement: Keep the old ellipsoids (and the whole state of the session) if
                the best bound gets worse for any problem.
            rescale_eta: Accepted for the interface of SplitBoundSession and ignored. The free
                ellipsoid multipliers are `eta = R^2 softplus(raw)` with `R^2` the largest
                squared semi-axis of their ellipsoid, and the rebuilt session keeps `raw`, so
                eta already scales with `R^2` of the new ellipsoids.

        Returns:
            True if the ellipsoids were replaced.
        """
        if not d:
            return False
        before = self.best.clone()
        layers = []
        for layer in self.split.problem.layers:
            if layer.name not in d:
                layers.append(layer)
                continue
            layers.append(layer.with_ellipsoids(d[layer.name].to(layer.domain.d)))
        saved = {name: getattr(self, name) for name in self._rebuilt_state}
        self._rebuild(replace(self.split.problem, layers=tuple(layers)))
        self.geometry_embedding_change = None
        if require_improvement and bool((self.best < before).any()):
            self.__dict__.update(saved)
            return False
        return True
