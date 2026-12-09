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
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .s_shaped import BoundSShaped
from ..sdp.constraints.quadratic_bounds import symmetric_curvature_provider
from ..sdp.constraints.sectors import area_first_minimax_gelu_sector_centers, gelu_sector_bounds
from .base import Interval, logger
from .activation_base import secant_slope


SQRT_2 = math.sqrt(2)
SQRT_2PI = math.sqrt(2 * math.pi)


def _gelu_derivative(x):
    return (0.5 * (1 + torch.erf(x / SQRT_2))
            + x * torch.exp(-0.5 * x ** 2) / SQRT_2PI)


def _gelu_second_derivative(x):
    return (2 - x ** 2) * torch.exp(-0.5 * x ** 2) / SQRT_2PI


class BoundGelu(BoundSShaped):
    sqrt_2 = SQRT_2
    # SDP-CROWN: GELU as a scalar function (see BoundTanh).
    sdp_activation_kind = 'gelu'
    sdp_activation_sector_centers = staticmethod(
        area_first_minimax_gelu_sector_centers)
    sdp_activation_sector_bounds = staticmethod(gelu_sector_bounds)
    sdp_activation_quadratic_bounds = staticmethod(
        symmetric_curvature_provider(F.gelu, _gelu_derivative, 1.0))
    # max gelu' = 1.1289... at z = sqrt(2), rounded up
    sdp_activation_lipschitz = 1.1290

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(
            attr, inputs, output_index, options,
            activation=('gelu', F.gelu, _gelu_derivative))
        self.ibp_intermediate = False
        self.d2_act_func = _gelu_second_derivative
        self._precomputed_table_key = None
        self.d_lower_right = None
        self.d_upper_right = None
        self.d_lower_left = None
        self.d_upper_left = None

    def _ensure_precomputed(self, reference):
        """Create GeLU tangent tables for this node's graph state."""
        key = (reference.dtype, reference.device)
        tables = (
            self.d_lower_right, self.d_upper_right,
            self.d_lower_left, self.d_upper_left,
        )
        if key == self._precomputed_table_key and all(
                table is not None for table in tables):
            return
        self.precompute_relaxation(
            self.act_func, self.d_act_func, reference=reference)
        self._precomputed_table_key = key

    def _init_masks(self, x):
        lower = x.lower
        upper = x.upper
        self.mask_left_pos = torch.logical_and(lower >= -self.sqrt_2, upper <= 0)
        self.mask_left_neg = upper <= -self.sqrt_2
        self.mask_left = torch.logical_xor(upper <= 0,
                torch.logical_or(self.mask_left_pos, self.mask_left_neg))

        self.mask_right_pos = lower >= self.sqrt_2
        self.mask_right_neg = torch.logical_and(upper <= self.sqrt_2, lower >= 0)
        self.mask_right = torch.logical_xor(lower >= 0,
                torch.logical_or(self.mask_right_pos, self.mask_right_neg))

        self.mask_2 = torch.logical_and(torch.logical_and(upper > 0, upper <= self.sqrt_2),
                    torch.logical_and(lower < 0, lower >= -self.sqrt_2))
        self.mask_left_3 = torch.logical_and(lower < -self.sqrt_2, torch.logical_and(
            upper > 0, upper <= self.sqrt_2))
        self.mask_right_3 = torch.logical_and(upper > self.sqrt_2, torch.logical_and(
            lower < 0, lower >= -self.sqrt_2))
        self.mask_4 = torch.logical_and(lower < -self.sqrt_2, upper > self.sqrt_2)
        self.mask_both = torch.logical_or(self.mask_2, torch.logical_or(self.mask_4,
                    torch.logical_or(self.mask_left_3, self.mask_right_3)))

    @torch.no_grad()
    def precompute_relaxation(
            self, func, dfunc, x_limit=1000, *, reference):
        """
        Populate the four d_lower/upper_left/right tangent tables for GeLU.

        Args:
            func: GeLU activation.
            dfunc: Derivative of func.
            x_limit: Lookup range magnitude.
            reference (Tensor): Supplies only dtype and device, not values or shape.
        """
        self.x_limit = x_limit
        self.step_pre = 0.01
        self.num_points_pre = int(self.x_limit / self.step_pre)
        max_iter = 100

        logger.debug('Precomputing relaxation for GeLU (pre-activation limit: %f)',
                     x_limit)

        def check_lower(upper, d):
            """Given two points upper, d (d <= upper), check if the slope at d
            will be less than f(upper) at upper."""
            k = dfunc(d)
            # Return True if the slope is a lower bound.
            return k * (upper - d) + func(d) <= func(upper)

        def check_upper(lower, d):
            """Given two points lower, d (d >= lower), check if the slope at d
            will be greater than f(lower) at lower."""
            k = dfunc(d)
            # Return True if the slope is a upper bound.
            return k * (lower - d) + func(d) >= func(lower)

        # Given an upper bound point (>=0), find a line that is guaranteed to
        # be a lower bound of this function.
        upper = self.step_pre * torch.arange(
            0, self.num_points_pre + 5,
            dtype=reference.dtype, device=reference.device) + self.sqrt_2
        r = torch.ones_like(upper)
        # Initial guess, the tangent line is at -1.
        l = -torch.ones_like(upper)
        while True:
            # Check if the tangent line at the guessed point is an lower bound at f(upper).
            checked = check_lower(upper, l).int()
            # If the initial guess is not smaller enough, then double it (-2, -4, etc).
            l = checked * l + (1 - checked) * (l * 2)
            if checked.sum() == l.numel():
                break
        # Now we have starting point at l, its tangent line is guaranteed to
        # be an lower bound at f(upper).
        # We want to further tighten this bound by moving it closer to 0.
        for _ in range(max_iter):
            # Binary search.
            m = (l + r) / 2
            checked = check_lower(upper, m).int()
            l = checked * m + (1 - checked) * l
            r = checked * r + (1 - checked) * m
        # At upper, a line with slope l is guaranteed to lower bound the function.
        self.d_lower_right = l.clone()

        # Do the same again:
        # Given an lower bound point (<=0), find a line that is guaranteed to
        # be an upper bound of this function.
        lower = (
            -self.step_pre * torch.arange(
                0, self.num_points_pre + 5,
                dtype=reference.dtype, device=reference.device
            ) + self.sqrt_2).clamp(min=0.01)
        l = torch.zeros_like(upper) + self.sqrt_2
        r = torch.zeros_like(upper) + x_limit
        while True:
            checked = check_upper(lower, r).int()
            r = checked * r + (1 - checked) * (r * 2)
            if checked.sum() == l.numel():
                break
        for _ in range(max_iter):
            m = (l + r) / 2
            checked = check_upper(lower, m).int()
            l = (1 - checked) * m + checked * l
            r = (1 - checked) * r + checked * m
        self.d_upper_right = r.clone()

        upper = -self.step_pre * torch.arange(
            0, self.num_points_pre + 5,
            dtype=reference.dtype, device=reference.device) - self.sqrt_2
        r = torch.zeros_like(upper) - 0.7517916
        # Initial guess, the tangent line is at -1.
        l = torch.zeros_like(upper) - self.sqrt_2
        while True:
            checked = check_lower(upper, r).int()
            r = checked * r + (1 - checked) * (r * 2)
            if checked.sum() == l.numel():
                break
        # Now we have starting point at l, its tangent line is guaranteed to be
        # an lower bound at f(upper).
        # We want to further tighten this bound by moving it closer to 0.
        for _ in range(max_iter):
            # Binary search.
            m = (l + r) / 2
            checked = check_lower(upper, m).int()
            l = (1 - checked) * m + checked * l
            r = (1 - checked) * r + checked * m
        # At upper, a line with slope l is guaranteed to lower bound the function.
        self.d_lower_left = r.clone()

        # Do the same again:
        # Given an lower bound point (<=0), find a line that is guaranteed to
        # be an upper bound of this function.
        lower = (
            self.step_pre * torch.arange(
                0, self.num_points_pre + 5,
                dtype=reference.dtype, device=reference.device
            ) - self.sqrt_2).clamp(max=0)
        l = torch.zeros_like(upper) - x_limit
        r = torch.zeros_like(upper) - self.sqrt_2
        while True:
            checked = check_upper(lower, l).int()
            l = checked * l + (1 - checked) * (l * 2)
            if checked.sum() == l.numel():
                break
        for _ in range(max_iter):
            m = (l + r) / 2
            checked = check_upper(lower, m).int()
            l = (1 - checked) * m + checked * l
            r = (1 - checked) * r + checked * m
        self.d_upper_left = r.clone()

        logger.debug('Done')

    def opt_init(self):
        super().opt_init()
        self.tp_right_lower_init = {}
        self.tp_right_upper_init = {}
        self.tp_left_lower_init = {}
        self.tp_left_upper_init = {}
        self.tp_both_lower_init = {}

    def _init_opt_parameters_impl(self, size_spec, name_start):
        """Implementation of init_opt_parameters for each start_node."""
        l, u = self.inputs[0].lower, self.inputs[0].upper
        shape = [size_spec] + list(l.shape)
        alpha = torch.empty(
            14, *shape, dtype=l.dtype, device=l.device)
        alpha.data[:4] = ((l + u) / 2).unsqueeze(0).expand(4, *shape)
        alpha.data[4:6] = self.tp_right_lower_init[name_start].expand(2, *shape)
        alpha.data[6:8] = self.tp_right_upper_init[name_start].expand(2, *shape)
        alpha.data[8:10] = self.tp_left_lower_init[name_start].expand(2, *shape)
        alpha.data[10:12] = self.tp_left_upper_init[name_start].expand(2, *shape)
        alpha.data[12:14] = self.tp_both_lower_init[name_start].expand(2, *shape)
        return alpha

    def forward(self, x):
        return F.gelu(x)

    def bound_relax_impl(self, x, func, dfunc):
        lower, upper = x.lower, x.upper
        y_l, y_u = func(lower), func(upper)
        # k_direct is the slope of the line directly connect
        # (lower, func(lower)), (upper, func(upper)).
        k_direct = k = secant_slope(lower, upper, y_l, y_u)

        # Fixed bounds that cannot be optimized. self.mask_neg are the masks
        # for neurons with upper bound <= 0.
        # Upper bound for the case of input lower bound <= 0, is always the direct line.
        self.add_linear_relaxation(
            mask=torch.logical_or(
                torch.logical_or(self.mask_left_pos, self.mask_right_neg),
                self.mask_both
            ), type='upper', k=k_direct, x0=lower, y0=y_l)
        # Lower bound for the case of input upper bound >= 0, is always the direct line.
        self.add_linear_relaxation(
            mask=torch.logical_or(self.mask_left_neg,
                    self.mask_right_pos), type='lower', k=k_direct, x0=lower, y0=y_l)

        # Indices of neurons with input upper bound >= sqrt(2),
        # whose optimal slope to lower bound on the right side was pre-computed.
        d_lower_right = self.retrieve_from_precompute(
            self.d_lower_right, upper - self.sqrt_2, lower)

        # Indices of neurons with input lower bound <= -sqrt(2),
        # whose optimal slope to lower bound on the left side was pre-computed.
        d_lower_left = self.retrieve_from_precompute(
            self.d_lower_left, -lower - self.sqrt_2, upper)

        # Indices of neurons with input lower bound <= sqrt(2),
        # whose optimal slope to upper bound on the right side was pre-computed.
        d_upper_right = self.retrieve_from_precompute(
            self.d_upper_right, -lower + self.sqrt_2, upper)

        # Indices of neurons with input lower bound <= sqrt(2),
        # whose optimal slope to upper bound on the right side was pre-computed.
        d_upper_left = self.retrieve_from_precompute(
            self.d_upper_left, -lower - self.sqrt_2, upper)

        if self.opt_stage in ['opt', 'reuse']:
            if not hasattr(self, 'alpha'):
                # Raise an error if alpha is not created.
                self._no_bound_parameters()
            ns = self._start

            # Clipping is done here rather than after `opt.step()` call
            # because it depends on pre-activation bounds
            self.alpha[ns].data[0:2] = torch.max(
                torch.min(self.alpha[ns][0:2], upper), lower)
            self.alpha[ns].data[2:4] = torch.max(
                torch.min(self.alpha[ns][2:4], upper), lower)
            self.alpha[ns].data[4:6] = torch.max(
                torch.min(self.alpha[ns][4:6], d_lower_right), lower)
            self.alpha[ns].data[6:8] = torch.max(
                self.alpha[ns][6:8], d_upper_right)
            self.alpha[ns].data[8:10] = torch.min(
                torch.max(self.alpha[ns][8:10], d_lower_left), upper)
            self.alpha[ns].data[10:12] = torch.min(
                self.alpha[ns][10:12], d_upper_left)
            self.alpha[ns].data[12:14] = torch.min(
                torch.max(self.alpha[ns][12:14], d_lower_left), d_lower_right)

            # shape [2, out_c, n, c, h, w].
            tp_pos = self.alpha[ns][0:2]  # For upper bound relaxation
            tp_neg = self.alpha[ns][2:4]  # For lower bound relaxation
            tp_right_lower = self.alpha[ns][4:6]
            tp_right_upper = self.alpha[ns][6:8]
            tp_left_lower = self.alpha[ns][8:10]
            tp_left_upper = self.alpha[ns][10:12]
            tp_both_lower = self.alpha[ns][12:14]

            # No need to use tangent line, when the tangent point is at the left
            # side of the preactivation lower bound. Simply connect the two sides.
            mask_direct = torch.logical_and(self.mask_right, k_direct < dfunc(lower))
            self.add_linear_relaxation(
                mask=mask_direct, type='lower', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_or(self.mask_right_3,
                    torch.logical_xor(self.mask_right, mask_direct)), type='lower',
                k=dfunc(tp_right_lower), x0=tp_right_lower)
            mask_direct = torch.logical_and(self.mask_left, k_direct > dfunc(upper))
            self.add_linear_relaxation(
                mask=mask_direct, type='lower', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_or(self.mask_left_3,
                    torch.logical_xor(self.mask_left, mask_direct)), type='lower',
                k=dfunc(tp_left_lower), x0=tp_left_lower)

            mask_direct = torch.logical_and(self.mask_right, k_direct < dfunc(upper))
            self.add_linear_relaxation(
                mask=mask_direct, type='upper', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_xor(self.mask_right, mask_direct), type='upper',
                k=dfunc(tp_right_upper), x0=tp_right_upper)
            mask_direct = torch.logical_and(self.mask_left, k_direct > dfunc(lower))
            self.add_linear_relaxation(
                mask=mask_direct, type='upper', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_xor(self.mask_left, mask_direct), type='upper',
                k=dfunc(tp_left_upper), x0=tp_left_upper)

            self.add_linear_relaxation(
                mask=self.mask_4, type='lower', k=dfunc(tp_both_lower), x0=tp_both_lower)
            self.add_linear_relaxation(
                mask=torch.logical_or(torch.logical_or(self.mask_left_pos, self.mask_right_neg),
                    self.mask_2), type='lower', k=dfunc(tp_neg), x0=tp_neg)
            self.add_linear_relaxation(
                mask=torch.logical_or(self.mask_right_pos,
                    self.mask_left_neg), type='upper', k=dfunc(tp_pos), x0=tp_pos)
        else:
            if self.opt_stage == 'init':
                # Initialize optimizable slope.
                tp_right_lower_init = d_lower_right.detach()
                tp_right_upper_init = d_upper_right.detach()
                tp_left_lower_init = d_lower_left.detach()
                tp_left_upper_init = d_upper_left.detach()
                tp_both_lower_init = d_lower_right.detach()

                ns = self._start
                self.tp_right_lower_init[ns] = tp_right_lower_init
                self.tp_right_upper_init[ns] = tp_right_upper_init
                self.tp_left_lower_init[ns] = tp_left_lower_init
                self.tp_left_upper_init[ns] = tp_left_upper_init
                self.tp_both_lower_init[ns] = tp_both_lower_init

            # Not optimized (vanilla CROWN bound).
            # Use the middle point slope as the lower/upper bound. Not optimized.
            m = (lower + upper) / 2
            y_m = func(m)
            k = dfunc(m)
            # Lower bound is the middle point slope for the case input upper bound <= 0.
            # Note that the upper bound in this case is the direct line between
            # (lower, func(lower)) and (upper, func(upper)).
            self.add_linear_relaxation(
                mask=torch.logical_or(
                    torch.logical_or(self.mask_left_pos, self.mask_right_neg),
                    self.mask_2
                ), type='lower', k=k, x0=m, y0=y_m)
            # Upper bound is the middle point slope for the case input lower bound >= 0.
            # Note that the lower bound in this case is the direct line between
            # (lower, func(lower)) and (upper, func(upper)).
            self.add_linear_relaxation(mask=torch.logical_or(self.mask_right_pos,
                    self.mask_left_neg), type='upper', k=k, x0=m, y0=y_m)

            # Now handle the case where input lower bound <=0 and upper bound >= 0.
            # A tangent line starting at d_lower is guaranteed to be a lower bound
            # given the input upper bound.
            mask_direct = torch.logical_and(self.mask_right, k_direct < dfunc(lower))
            self.add_linear_relaxation(mask=mask_direct, type='lower', k=k_direct, x0=lower, y0=y_l)
            # Otherwise we do not use the direct line, we use the d_lower slope.
            self.add_linear_relaxation(
                mask=torch.logical_or(torch.logical_or(self.mask_right_3, self.mask_4),
                    torch.logical_xor(self.mask_right, mask_direct)), type='lower',
                k=dfunc(d_lower_right), x0=d_lower_right)
            mask_direct = torch.logical_and(self.mask_left, k_direct > dfunc(upper))
            self.add_linear_relaxation(mask=mask_direct, type='lower', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_or(self.mask_left_3,
                    torch.logical_xor(self.mask_left, mask_direct)), type='lower',
                k=dfunc(d_lower_left), x0=d_lower_left)

            mask_direct = torch.logical_and(self.mask_right, k_direct < dfunc(upper))
            self.add_linear_relaxation(
                mask=mask_direct, type='upper', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_xor(self.mask_right, mask_direct), type='upper',
                k=dfunc(d_upper_right), x0=d_upper_right)
            mask_direct = torch.logical_and(self.mask_left, k_direct > dfunc(lower))
            self.add_linear_relaxation(
                mask=mask_direct, type='upper', k=k_direct, x0=lower, y0=y_l)
            self.add_linear_relaxation(
                mask=torch.logical_xor(self.mask_left, mask_direct), type='upper',
                k=dfunc(d_upper_left), x0=d_upper_left)

    def _supports_same_slope(self):
        return True

    def bound_relax(self, x, init=False, dim_opt=None):
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='gelu')
        if self.get_bound_opt('same_slope', False):
            if init:
                self.init_linear_relaxation(x, dim_opt)
            self.bound_relax_impl_same_slope(x, self.act_func, self.d_act_func)
            return
        self._ensure_precomputed(x.lower)
        if init:
            self.init_linear_relaxation(x, dim_opt)
        self.bound_relax_impl(x, self.act_func, self.d_act_func)

    def bound_relax_impl_same_slope(self, x, func, dfunc):
        """Same-slope relaxation of GELU (chord slope `k`).

        The biases are the extrema of `g(t) = f(t) - k t`. `f'` is monotone on the pieces
        cut by `-sqrt(2)` and `sqrt(2)`, so each piece holds at most one zero of `g'`,
        bracketed by bisection; the margin `max(|g'(a)|, |g'(b)|) (b - a)` of the final
        bracket `[a, b]` encloses `g` at the zero. Cut points and brackets are held fixed
        during differentiation.
        """
        lower, upper = x.lower, x.upper
        y_l, y_u = func(lower), func(upper)
        width = upper - lower
        safe_width = torch.where(width > 0, width, torch.ones_like(width))
        k = torch.where(width > 0, (y_u - y_l) / safe_width, dfunc(lower))

        # 1. Cut points [..., 4]: the two ends and -sqrt(2), sqrt(2) clamped into the interval.
        low, high = lower.detach(), upper.detach()
        cut = torch.full_like(low, self.sqrt_2)
        points = torch.stack(
            (low, torch.minimum(torch.maximum(-cut, low), high),
             torch.minimum(torch.maximum(cut, low), high), high), dim=-1)
        slope = k.unsqueeze(-1)
        values = func(points) - slope * points
        lower_bias = values.min(dim=-1).values
        upper_bias = values.max(dim=-1).values

        # 2. The three pieces [..., 3]; g' changing sign over a piece means a zero inside.
        fixed_slope = slope.detach()
        left, right = points[..., :-1], points[..., 1:]
        residual_left = dfunc(left) - fixed_slope
        residual_right = dfunc(right) - fixed_slope
        active = (right > left) & (residual_left * residual_right < 0)
        for _ in range(8 + torch.finfo(lower.dtype).bits):
            middle = 0.5 * left + 0.5 * right
            residual_middle = dfunc(middle) - fixed_slope
            # The zero is on the side of `middle` where the sign changes.
            keep_right = active & ((residual_middle > 0) == (residual_left > 0))
            keep_left = active & ~keep_right
            left = torch.where(keep_right, middle, left)
            residual_left = torch.where(keep_right, residual_middle, residual_left)
            right = torch.where(keep_left, middle, right)
            residual_right = torch.where(keep_left, residual_middle, residual_right)

        # 3. The value of g at a zero, enclosed from the bracket.
        at_bracket = func(left) - slope * left
        margin = torch.maximum(residual_left.abs(), residual_right.abs()) * (right - left)
        infinity = torch.full_like(at_bracket, torch.inf)
        lower_bias = torch.minimum(
            lower_bias, torch.where(active, at_bracket - margin, infinity).min(dim=-1).values)
        upper_bias = torch.maximum(
            upper_bias, torch.where(active, at_bracket + margin, -infinity).max(dim=-1).values)

        self.add_linear_relaxation(
            mask=None, type='lower', k=k, x0=0, y0=lower_bias)
        self.add_linear_relaxation(
            mask=None, type='upper', k=k, x0=0, y0=upper_bias)

    def interval_propagate(self, *v):
        lower, upper = v[0].lower, v[0].upper
        value_lower, value_upper = self.forward(lower), self.forward(upper)
        minimum = torch.minimum(value_lower, value_upper)
        # GELU decreases to its unique minimizer and then increases.
        # The maximum is at an endpoint. The minimum also considers the
        # stationary point when it lies strictly between the endpoints.
        minimizer = lower.new_tensor(-0.7517915246935645)
        contains_minimizer = (lower < minimizer) & (minimizer < upper)
        minimum = torch.where(
            contains_minimizer,
            torch.minimum(minimum, self.forward(minimizer)), minimum)
        return Interval(minimum, torch.maximum(value_lower, value_upper))


class GELUOp(torch.autograd.Function):
    sqrt_2 = math.sqrt(2)
    sqrt_2pi = math.sqrt(2 * math.pi)

    @staticmethod
    def symbolic(g, x):
        return g.op('custom::Gelu', x)

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.nn.functional.gelu(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = (0.5 * (1 + torch.erf(x / GELUOp.sqrt_2))
                + x * torch.exp(-0.5 * x ** 2) / GELUOp.sqrt_2pi)
        return grad_input * grad


class GELU(nn.Module):
    def forward(self, x):
        return GELUOp.apply(x)
