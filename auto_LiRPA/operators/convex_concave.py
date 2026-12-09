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
"""Nonlinear functions that are either convex or convave within the entire domain."""
import torch
from torch.nn import Module
from .base import *
from .activation_base import BoundActivation, BoundOptimizableActivation, secant_slope
from .clampmult import multiply_by_A_signs


class BoundLog(BoundActivation):

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.range_l = 1e-6

    @staticmethod
    def _check_real_domain(lower):
        if (lower <= 0).any():
            raise OperatorDomainError(
                'log',
                'input bounds require a strictly positive lower bound',
            )

    def forward(self, x):
        # NOTE adhoc implementation for loss fusion
        if self.loss_fusion:
            return torch.logsumexp(self.inputs[0].inputs[0].inputs[0].forward_value, dim=-1)
        return torch.log(x)

    def bound_relax(self, x, init=False):
        self._check_real_domain(x.lower)
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='log')
        if init:
            self.init_linear_relaxation(x)
        rl, ru = self.forward(x.lower), self.forward(x.upper)
        ku = secant_slope(x.lower, x.upper, rl, ru)
        self.add_linear_relaxation(mask=None, type='lower', k=ku, x0=x.lower, y0=rl)
        m = (x.lower + x.upper) / 2
        k = torch.reciprocal(m)
        rm = self.forward(m)
        self.add_linear_relaxation(mask=None, type='upper', k=k, x0=m, y0=rm)

    def interval_propagate(self, *v):
        # NOTE adhoc implementation for loss fusion
        if self.loss_fusion:
            par = self.inputs[0].inputs[0].inputs[0]
            lower = torch.logsumexp(par.lower, dim=-1)
            upper = torch.logsumexp(par.upper, dim=-1)
            return Interval(lower, upper)
        self._check_real_domain(v[0].lower)
        return super().interval_propagate(*v)

    def bound_backward(self, last_lA, last_uA, x, **kwargs):
        A, lbias, ubias = super().bound_backward(last_lA, last_uA, x)
        # NOTE adhoc implementation for loss fusion
        if self.loss_fusion:
            assert A[0][0] is None
            exp_module = self.inputs[0].inputs[0]
            ubias = ubias + self.get_bias(A[0][1], exp_module.max_input.squeeze(-1))
        return A, lbias, ubias


class BoundSqrt(BoundOptimizableActivation):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.use_prior_constraint = True
        self.has_constraint = True
        self.range_l = 1e-6

    @staticmethod
    def _check_real_domain(lower):
        if (lower < 0).any():
            raise OperatorDomainError(
                'sqrt',
                'input bounds require a non-negative lower bound',
            )

    def forward(self, x):
        return torch.sqrt(x)

    def bound_relax(self, x, init=False, dim_opt=None):
        self._check_real_domain(x.lower)
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='sqrt')
        if init:
            self.init_linear_relaxation(x, dim_opt)

        if self.opt_stage in ['opt', 'reuse']:
            self.alpha[self._start].data[:2] = torch.min(torch.max(
                self.alpha[self._start].data[:2], x.lower), x.upper)
            mid = self.alpha[self._start]
        else:
            mid = (x.lower + x.upper) / 2
        # The square-root derivative is infinite at zero, but a zero-width
        # interval at zero is represented exactly by the constant line y = 0.
        fixed_zero = (x.lower == 0) & (x.upper == 0)
        safe_mid = torch.where(fixed_zero, torch.ones_like(mid), mid)
        k = 0.5 / self.forward(safe_mid)
        k = torch.where(fixed_zero, torch.zeros_like(k), k)
        mid_value = self.forward(safe_mid)
        mid_value = torch.where(
            fixed_zero, torch.zeros_like(mid_value), mid_value)
        self.add_linear_relaxation(
            mask=None, type='upper', k=k, x0=mid, y0=mid_value)

        sqrt_l = self.forward(x.lower)
        sqrt_u = self.forward(x.upper)
        k = secant_slope(x.lower, x.upper, sqrt_l, sqrt_u)
        self.add_linear_relaxation(mask=None, type='lower', k=k, x0=x.lower)

    def interval_propagate(self, *v):
        self._check_real_domain(v[0].lower)
        return super().interval_propagate(*v)

    def bound_backward(self, last_lA, last_uA, x, **kwargs):
        if self.use_prior_constraint and self.check_constraint_available(x):
            if hasattr(x, 'cstr_interval'):
                del x.cstr_interval
                del x.cstr_lower
                del x.cstr_upper

            constraint = self._ibp_constraint(
                x, delete_bounds_after_use=True)
            x_l, x_u = constraint.lower, constraint.upper
            x_u = torch.max(x_u, x_l + 1e-8)
        return super().bound_backward(last_lA, last_uA, x, **kwargs)

    def clamp_interim_bounds(self):
        self.cstr_lower = self.lower.clamp(min=0)
        self.cstr_upper = self.upper.clamp(min=0)
        self.cstr_interval = Interval(
            self.cstr_lower, self.cstr_upper)

    def _init_opt_parameters_impl(self, size_spec, **kwargs):
        """Implementation of init_opt_parameters for each start_node."""
        l, u = self.inputs[0].lower, self.inputs[0].upper
        alpha = torch.empty(
            2, size_spec, *l.shape, dtype=l.dtype, device=l.device)
        alpha.data[:2] = (l + u) / 2
        return alpha


class BoundReciprocal(BoundOptimizableActivation):

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.splittable = True
        self.range_l = 1e-6

    def forward(self, x):
        return torch.reciprocal(x)

    def interval_propagate(self, *v):
        h_L = v[0].lower
        h_U = v[0].upper
        lower = torch.reciprocal(h_U)
        upper = torch.reciprocal(h_L)

        # reciprocal(h_U), reciprocal(h_L) already handle intervals strictly
        # on either side of zero and [0, h_U], since reciprocal(+0) is +inf.
        # Correct the remaining singular cases: crossing zero needs the full
        # real hull, approaching zero from below needs a -inf lower bound, and
        # the zero-only interval is conservatively treated as fully unbounded.
        crosses_zero = (h_L < 0) & (h_U > 0)
        negative_to_zero = (h_L < 0) & (h_U == 0)
        zero_only = (h_L == 0) & (h_U == 0)

        lower = torch.where(
            crosses_zero | negative_to_zero | zero_only,
            torch.full_like(lower, -torch.inf),
            lower)
        upper = torch.where(
            crosses_zero | (h_L == 0),
            torch.full_like(upper, torch.inf),
            upper)
        return Interval(lower, upper)

    def bound_relax(self, x, init=False, dim_opt=None):
        if ((x.lower <= 0) & (x.upper >= 0)).any():
            raise OperatorDomainError(
                'reciprocal',
                'linear bound propagation input interval contains zero',
            )
        positive = x.lower > 0
        negative = x.upper < 0

        # Use the finite endpoint to choose a tangent for one-sided unbounded
        # intervals. Their asymptotic relaxations are assigned below.
        unbounded_lower = torch.isneginf(x.lower)
        unbounded_upper = torch.isposinf(x.upper)
        finite_lower = torch.where(
            unbounded_lower, x.upper, x.lower)
        finite_upper = torch.where(
            unbounded_upper, x.lower, x.upper)
        self.require_finite_relaxation_bounds(
            finite_lower, finite_upper, operator='reciprocal')
        if init:
            self.init_linear_relaxation(x, dim_opt)

        # Reciprocal is convex on (0, +inf) and concave on (-inf, 0), so the
        # secant and tangent exchange their upper/lower roles across zero.
        secant_k = -1. / (x.lower * x.upper)
        secant_x0 = torch.where(positive, x.lower, x.upper)
        self.add_linear_relaxation(
            mask=positive, type='upper', k=secant_k, x0=secant_x0)
        self.add_linear_relaxation(
            mask=negative, type='lower', k=secant_k, x0=secant_x0)

        if self.opt_stage in ['opt', 'reuse']:
            self.alpha[self._start].data[:2] = torch.min(torch.max(
                self.alpha[self._start].data[:2], finite_lower), finite_upper)
            mid = torch.where(
                positive,
                self.alpha[self._start].clamp(min=0.01),
                self.alpha[self._start].clamp(max=-0.01),
            )
        else:
            mid = (finite_lower + finite_upper) / 2

        tangent_k = -1. / (mid**2)
        self.add_linear_relaxation(
            mask=positive, type='lower', k=tangent_k, x0=mid)
        self.add_linear_relaxation(
            mask=negative, type='upper', k=tangent_k, x0=mid)

        self.lw[..., unbounded_upper] = 0
        self.lb[..., unbounded_upper] = 0
        self.uw[..., unbounded_lower] = 0
        self.ub[..., unbounded_lower] = 0

    def _init_opt_parameters_impl(self, size_spec, **kwargs):
        """Implementation of init_opt_parameters for each start_node."""
        l, u = self.inputs[0].lower, self.inputs[0].upper
        alpha = torch.empty(
            2, size_spec, *l.shape, dtype=l.dtype, device=l.device)
        finite_lower = torch.where(torch.isneginf(l), u, l)
        finite_upper = torch.where(torch.isposinf(u), l, u)
        alpha.data[:2] = (finite_lower + finite_upper) / 2
        return alpha

    def build_gradient_node(self, grad_upstream):
        return [(ReciprocalGrad(), (grad_upstream, self.inputs[0].forward_value), [self.inputs[0]])]


class ReciprocalGrad(Module):
    def __init__(self):
        super().__init__()

    def forward(self, g, x):
        # partial derivative of 1/x is -1/x^2
        return -g / torch.square(x).unsqueeze(1)


class BoundExp(BoundOptimizableActivation):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        if options is None:
            options = {}
        self.options = options.get('exp', {})
        self.max_input = 0

    def forward(self, x):
        if self.loss_fusion and self.options != 'no-max-input':
            self.max_input = torch.max(x, dim=-1, keepdim=True)[0].detach()
            return torch.exp(x - self.max_input)
        return torch.exp(x)

    def interval_propagate(self, *v):
        assert len(v) == 1
        # unary monotonous functions only
        h_L, h_U = v[0].lower, v[0].upper
        if self.loss_fusion and self.options != 'no-max-input':
            self.max_input = torch.max(h_U, dim=-1, keepdim=True)[0]
            h_L, h_U = h_L - self.max_input, h_U - self.max_input
        else:
            self.max_input = 0
        return Interval(torch.exp(h_L), torch.exp(h_U))

    def bound_forward(self, dim_in, x):
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='exp')
        m = torch.min((x.lower + x.upper) / 2, x.lower + 0.99)

        exp_l, exp_m, exp_u = torch.exp(x.lower), torch.exp(m), torch.exp(x.upper)

        kl = exp_m
        lw = x.lw * kl.unsqueeze(1)
        lb = kl * (x.lb - m + 1)

        ku = secant_slope(x.lower, x.upper, exp_l, exp_u)
        uw = x.uw * ku.unsqueeze(1)
        ub = x.ub * ku - ku * x.lower + exp_l

        return LinearBound(lw, lb, uw, ub)

    def bound_backward(self, last_lA, last_uA, x, start_node=None,
                       start_shape=None, reduce_bias=True, **kwargs):
        # Special case when computing log_softmax (FIXME: find a better solution, this trigger condition is not reliable).
        if self.loss_fusion and last_lA is None and last_uA is not None and torch.min(
                last_uA) >= 0 and x.batch_dim != -1:
            self.require_finite_relaxation_bounds(x.lower, x.upper, operator='exp')
            # Adding an extra bias term to the input. This is equivalent to adding a constant and subtract layer before exp.
            # Note that we also need to adjust the bias term at the end.
            if self.options == 'no-detach':
                self.max_input = torch.max(x.upper, dim=-1, keepdim=True)[0]
            elif self.options != 'no-max-input':
                self.max_input = torch.max(x.upper, dim=-1, keepdim=True)[0].detach()
            else:
                self.max_input = 0
            adjusted_lower = x.lower - self.max_input
            adjusted_upper = x.upper - self.max_input
            # relaxation for upper bound only (used in loss fusion)
            exp_l, exp_u = torch.exp(adjusted_lower), torch.exp(adjusted_upper)
            k = secant_slope(adjusted_lower, adjusted_upper, exp_l, exp_u)
            if k.requires_grad:
                k = k.clamp(min=1e-8)
            uA = last_uA * k.unsqueeze(0)
            ubias = last_uA * (-adjusted_lower * k + exp_l).unsqueeze(0)

            if ubias.ndim > 2:
                ubias = torch.sum(ubias, dim=tuple(range(2, ubias.ndim)))
            # Also adjust the missing ubias term.
            if uA.ndim > self.max_input.ndim:
                A = torch.sum(uA, dim=tuple(range(self.max_input.ndim, uA.ndim)))
            else:
                A = uA

            # These should hold true in loss fusion
            assert self.batch_dim == 0
            assert A.shape[0] == 1

            batch_size = A.shape[1]
            ubias -= (A.reshape(batch_size, -1) * self.max_input.reshape(batch_size, -1)).sum(dim=-1).unsqueeze(0)
            return [(None, uA)], 0, ubias
        else:
            self._start = start_node.name
            optimized = self.opt_stage in ['opt', 'reuse']
            self.bound_relax(x, init=True, dim_opt=start_shape if optimized else None)

            def propagate(last_A, lower):
                if last_A is None:
                    return None, 0
                index = 0 if lower else 1
                planes = [self.lw, self.lb, self.uw, self.ub]
                planes = [v[index] if optimized else v.unsqueeze(0) for v in planes]
                planes = [maybe_unfold_patches(v, last_A) for v in planes]
                unstable = kwargs.get('unstable_idx')
                if optimized and unstable is not None and isinstance(last_A, Tensor):
                    if isinstance(unstable, tuple):
                        c, h, w = unstable
                        height, width = start_node.output_shape[-2:]
                        unstable = (c * height + h) * width + w
                    planes = [v if v.shape[0] == 1 else self.non_deter_index_select(
                        v, index=unstable, dim=0) for v in planes]
                if self.batch_dim == -1:
                    assert reduce_bias and not optimized
                    planes = [v.unsqueeze(1) for v in planes]
                lw, lb, uw, ub = planes
                wp, bp, wn, bn = (lw, lb, uw, ub) if lower else (uw, ub, lw, lb)
                patches = isinstance(last_A, Patches)
                coefficients = last_A.patches if patches else last_A
                # Only a strictly signed coefficient selects a relaxation.
                # Determine discarded rows before the shared sign multiplication.
                unavailable = (((coefficients > 0) & (~torch.isfinite(wp) | ~torch.isfinite(bp)))
                               | ((coefficients < 0) & (~torch.isfinite(wn) | ~torch.isfinite(bn))))
                row_dims = (coefficients.ndim - 3 if patches and coefficients.ndim != 6 else 2)
                bad = (unavailable.flatten(row_dims).any(-1)
                       if reduce_bias and unavailable.ndim > row_dims else unavailable)
                mask = bad.reshape(*bad.shape, *([1] * (coefficients.ndim - bad.ndim)))
                safe = torch.where(mask, 0., coefficients)
                safe_A = last_A.create_similar(safe) if patches else safe
                # Unselected unavailable planes also need finite placeholders:
                # zero rows must never evaluate 0 * infinity.
                wp, bp, wn, bn = [torch.where(torch.isfinite(v), v, 0.) for v in (wp, bp, wn, bn)]
                if self.batch_dim == -1:
                    # Match BoundActivation: zero takes the negative-side derivative.
                    positive = safe > 0
                    A = safe * torch.where(positive, wp, wn)
                    bias = safe * torch.where(positive, bp, bn)
                    if bias.ndim > 2:
                        bias = bias.sum(dim=tuple(range(2, bias.ndim)))
                else:
                    A, bias = multiply_by_A_signs(
                        safe_A, wp, wn, bp, bn, reduce_bias=reduce_bias,
                        patches_padding_pos_masked=self.get_bound_opt(
                            'clampmult_patches_padding_pos_masked', False))
                bias = torch.where(bad.reshape_as(bias), -torch.inf if lower else torch.inf, bias)
                return A, bias

            lA, lbias = propagate(last_lA, True)
            uA, ubias = propagate(last_uA, False)
            last_A = last_lA if last_lA is not None else last_uA
            if not optimized and isinstance(last_A, Patches):
                product = (lA if lA is not None else uA).patches
                self.patch_size[start_node.name] = (
                    [last_A.output_shape[1], product.size(1), *last_A.output_shape[2:4],
                     *product.shape[-3:]] if last_A.unstable_idx is not None else product.size())
            lA, lbias = self._repair_affine_rows(lA, lbias, last_lA, lower=True)
            uA, ubias = self._repair_affine_rows(uA, ubias, last_uA, lower=False)
            return [(lA, uA)], lbias, ubias

    @staticmethod
    def _repair_affine_rows(A, bias, last_A, lower):
        """An unavailable affine row falls back to exp's signed global range."""
        if A is None or bias.numel() == 0:
            return A, bias
        coefficients = A.patches if isinstance(A, Patches) else A
        # Each bias entry corresponds to a dense specification, a patch
        # position, or a single product when the bias reduction is deferred.
        finite = torch.isfinite(coefficients).reshape(bias.numel(), -1).all(1)
        offsets = bias.reshape(-1)
        unbounded = -torch.inf if lower else torch.inf
        invalid = ~finite | offsets.isnan() | (offsets == -unbounded)
        if not invalid.any():
            return A, bias

        rows = coefficients.reshape(bias.numel(), -1)
        incoming = last_A.patches if isinstance(last_A, Patches) else last_A
        incoming = incoming.reshape_as(rows)
        # exp is nonnegative, giving a finite global bound only on the
        # lower side of a nonnegative row or the upper side of a nonpositive row.
        finite_side = (incoming >= 0).all(1) if lower else (incoming <= 0).all(1)
        finite_side = finite_side & torch.isfinite(incoming).all(1)
        fallback = torch.full_like(offsets, unbounded).masked_fill(finite_side, 0.)
        repaired = torch.where(invalid.unsqueeze(1), 0., rows).reshape_as(coefficients)
        if isinstance(A, Patches):
            repaired = A.create_similar(repaired)
        return repaired, torch.where(invalid, fallback, offsets).reshape_as(bias)

    def bound_relax(self, x, init=False, dim_opt=None):
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='exp')
        if init:
            self.init_linear_relaxation(x, dim_opt)
        l, u = x.lower, x.upper
        if self.opt_stage in ['opt', 'reuse']:
            self.alpha[self._start].data[:2] = torch.min(torch.max(
                self.alpha[self._start].data[:2], x.lower), x.upper)
            m = torch.min(self.alpha[self._start], x.lower + 0.99)
        else:
            m = torch.min((x.lower + x.upper) / 2, x.lower + 0.99)
        exp_l, exp_m, exp_u = torch.exp(x.lower), torch.exp(m), torch.exp(x.upper)
        k = exp_m
        self.add_linear_relaxation(mask=None, type='lower', k=k, x0=m, y0=exp_m)
        k = secant_slope(l, u, exp_l, exp_u)
        self.add_linear_relaxation(mask=None, type='upper', k=k, x0=l, y0=exp_l)
        # On overflow, use the valid planes exp(x) >= 0 and exp(x) <= +inf.
        overflow = ~(torch.isfinite(self.lw) & torch.isfinite(self.lb))
        self.lw.masked_fill_(overflow, 0.)
        self.lb.masked_fill_(overflow, 0.)
        overflow = ~(torch.isfinite(self.uw) & torch.isfinite(self.ub))
        self.uw.masked_fill_(overflow, 0.)
        self.ub.masked_fill_(overflow, torch.inf)

    def _init_opt_parameters_impl(self, size_spec, **kwargs):
        """Implementation of init_opt_parameters for each start_node."""
        l, u = self.inputs[0].lower, self.inputs[0].upper
        alpha = torch.empty(
            2, size_spec, *l.shape, dtype=l.dtype, device=l.device)
        alpha.data[:2] = (l + u) / 2
        return alpha

    def build_gradient_node(self, grad_upstream):
        if self.loss_fusion:
            raise NotImplementedError('Gradient computation for exp with loss fusion is not supported.')
        return [(ExpGrad(), (grad_upstream, self.inputs[0].forward_value), [self.inputs[0]])]


class ExpGrad(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, g, preact):
        # exp'(x) = exp(x)
        return g * torch.exp(preact).unsqueeze(1)
