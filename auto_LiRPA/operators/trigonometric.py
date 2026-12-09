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
from types import SimpleNamespace

import torch
from torch.autograd import Function

from .activation_base import BoundActivation
from .base import Interval, OperatorCapabilityError, OperatorDomainError
from .s_shaped import BoundSShaped
from ..sdp.constraints.quadratic_bounds import symmetric_curvature_provider
from ..sdp.constraints.sectors import area_first_minimax_sin_sector_centers, sin_sector_bounds


class BoundSin(BoundSShaped):
    func, d_func = torch.sin, torch.cos
    n_table_entries = 1001
    # SDP-CROWN: sin as a scalar function (see BoundTanh).
    sdp_activation_kind = 'sin'
    sdp_activation_sector_centers = staticmethod(
        area_first_minimax_sin_sector_centers)
    sdp_activation_sector_bounds = staticmethod(sin_sector_bounds)
    sdp_activation_quadratic_bounds = staticmethod(
        symmetric_curvature_provider(torch.sin, torch.cos, 1.0))
    sdp_activation_lipschitz = 1.0

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.ibp_intermediate = True
        self.activation_name = 'sin'
        self.act_func = torch.sin
        self.d_act_func = torch.cos

        # Bound limits used by IBP.
        self.ibp_max_point = torch.pi / 2
        self.ibp_min_point = torch.pi * 3 / 2

        self._precomputed_table_key = None
        self.all_table_x = None
        self.xl_lower_tb = None
        self.xl_upper_tb = None
        self.xu_lower_tb = None
        self.xu_upper_tb = None

    def _supports_same_slope(self):
        return True

    def bound_relax(self, x, init=False, dim_opt=None):
        if not self.get_bound_opt('same_slope', False):
            return super().bound_relax(x, init=init, dim_opt=dim_opt)

        self.require_finite_relaxation_bounds(
            x.lower, x.upper, operator=self.activation_name)
        period = 2 * torch.pi
        full_period = x.upper - x.lower >= period
        # Full-period boxes use the global range. Mask their endpoints before
        # arithmetic so even finite boxes with overflowing widths stay finite.
        lower = torch.where(full_period, 0., x.lower)
        upper = torch.where(full_period, 0., x.upper)
        width = upper - lower
        midpoint = lower + width / 2
        # sin(u)-sin(l) = 2*cos((l+u)/2)*sin((u-l)/2). The sinc form
        # gives the chord slope continuously at zero width.
        slope = torch.cos(midpoint) * torch.sinc(width / period)
        # In exact arithmetic, min/max of g(t)=sin(t)-slope*t on the box
        # give biases satisfying slope*t+lb <= sin(t) <= slope*t+ub.
        # A closed interval's residual extrema occur at endpoints or where
        # g'(t)=cos(t)-slope=0; a point box needs only its endpoint.
        residual_lower = torch.sin(lower) - slope * lower
        residual_upper = torch.sin(upper) - slope * upper
        lower_bias = torch.minimum(residual_lower, residual_upper)
        upper_bias = torch.maximum(residual_lower, residual_upper)

        # Stationary points are +/-acos(slope)+2*n*pi. Each family has at most
        # one point in a box shorter than a full period. Ceil selects its first
        # member at or above lower; an absent member clamps to the endpoint
        # upper. Together with the endpoints, this covers every residual extremum.
        # Holding the candidates fixed avoids the singular derivative of acos
        # at slopes +/-1; bias gradients still flow through slope and endpoints.
        angle = torch.acos(slope.detach().clamp(-1., 1.))
        for phase in (angle, -angle):
            candidate = phase + torch.ceil((lower.detach() - phase) / period) * period
            candidate = candidate.clamp(min=lower, max=upper)
            residual = torch.sin(candidate) - slope * candidate
            lower_bias = torch.minimum(lower_bias, residual)
            upper_bias = torch.maximum(upper_bias, residual)

        # Phase reduction and affine biases lose absolute precision with the
        # angle's magnitude. Expand the enclosure before selecting its range.
        roundoff = 8 * torch.finfo(lower.dtype).eps * (
            1 + torch.maximum(lower.abs(), upper.abs()))
        lower_bias = lower_bias - roundoff
        upper_bias = upper_bias + roundoff
        # Since -1 <= sin(t) <= 1, the horizontal enclosure is valid for any
        # box. Either selection therefore preserves the bounding inequalities.
        use_range = full_period | (upper_bias - lower_bias >= 2)
        self.lw = self.uw = torch.where(use_range, 0., slope)
        self.lb = torch.where(use_range, -1., lower_bias)
        self.ub = torch.where(use_range, 1., upper_bias)

    def _ensure_precomputed(self, reference):
        """Create periodic relaxation tables for this node's graph state."""
        key = (reference.dtype, reference.device)
        tables = (
            self.d_lower, self.d_upper, self.all_table_x,
            self.xl_lower_tb, self.xl_upper_tb,
            self.xu_lower_tb, self.xu_upper_tb,
        )
        if key == self._precomputed_table_key and all(
                table is not None for table in tables):
            return
        self.all_table_x = torch.linspace(
            0, 2 * torch.pi, BoundSin.n_table_entries,
            dtype=reference.dtype, device=reference.device)
        self.precompute_relaxation(
            self.act_func, self.d_act_func, x_limit=torch.pi / 2,
            reference=reference)
        self.xl_lower_tb = self.get_lower_left_bound(self.all_table_x)
        self.xl_upper_tb = self.get_upper_left_bound(self.all_table_x)
        self.xu_lower_tb = self.get_lower_right_bound(self.all_table_x)
        self.xu_upper_tb = self.get_upper_right_bound(self.all_table_x)
        self._precomputed_table_key = key

    def d2_act_func(self, x):
        return -torch.sin(x)

    def _init_opt_parameters_impl(self, size_spec, name_start):
        """Implementation of init_opt_parameters for each start_node."""
        l, u = self.inputs[0].lower, self.inputs[0].upper
        shape = [size_spec] + list(l.shape)
        alpha = torch.empty(
            12, *shape, dtype=l.dtype, device=l.device)
        alpha.data[:4] = ((l + u) / 2).unsqueeze(0).expand(4, *shape)
        alpha.data[4:6] = self.tp_both_lower_init[name_start].expand(2, *shape)
        alpha.data[6:8] = self.tp_both_upper_init[name_start].expand(2, *shape)
        alpha.data[8:10] = self.tp_lower_init[name_start].expand(2, *shape)
        alpha.data[10:12] = self.tp_upper_init[name_start].expand(2, *shape)
        return alpha

    def opt_init(self):
        super().opt_init()
        self.tp_both_lower_init = {}
        self.tp_both_upper_init = {}
        self.tp_lower_init = {}
        self.tp_upper_init = {}

    def branch_input_domain(self, lb, ub):
        # Map all input lower and upper bounds to the [0, 2*pi] interval.
        lb_clamped = lb - torch.floor(lb / (2 * torch.pi)) * (2 * torch.pi)
        ub_clamped = ub - torch.floor(ub / (2 * torch.pi)) * (2 * torch.pi)

        # Mask the mapped lower and upper bounds according to whether they are in [0, 0.5*pi), [0.5*pi, pi),
        # [pi, 1.5*pi), or [1.5*pi, 2*pi).
        mask_lb_1 = torch.logical_and(lb_clamped >= 0, lb_clamped < torch.pi / 2)
        mask_lb_2 = torch.logical_and(lb_clamped >= torch.pi / 2, lb_clamped < torch.pi)
        mask_lb_3 = torch.logical_and(lb_clamped >= torch.pi, lb_clamped < 3 * torch.pi / 2)
        mask_lb_4 = torch.logical_and(lb_clamped >= 3 * torch.pi / 2, lb_clamped < 2 * torch.pi)

        mask_ub_1 = torch.logical_and(ub_clamped >= 0, ub_clamped < torch.pi / 2)
        mask_ub_2 = torch.logical_and(ub_clamped >= torch.pi / 2, ub_clamped < torch.pi)
        mask_ub_3 = torch.logical_and(ub_clamped >= torch.pi, ub_clamped < 3 * torch.pi / 2)
        mask_ub_4 = torch.logical_and(ub_clamped >= 3 * torch.pi / 2, ub_clamped < 2 * torch.pi)

        self.sigmoid_like_mask = torch.logical_and(
            ub - lb <= torch.pi,
            torch.logical_or(
                torch.logical_and(
                    torch.logical_or(mask_lb_2, mask_lb_3),
                    torch.logical_or(mask_ub_2, mask_ub_3)
                ),
                torch.logical_and(
                    torch.logical_or(mask_lb_1, mask_lb_4),
                    torch.logical_or(mask_ub_1, mask_ub_4)
                )
            )
        )
        self.branch_mask = torch.logical_not(self.sigmoid_like_mask)

        self.mask_neg = torch.logical_and(torch.logical_or(mask_lb_3, mask_lb_4),
                                          torch.logical_and(torch.logical_or(mask_ub_3, mask_ub_4),
                                                            self.sigmoid_like_mask))

        self.mask_pos = torch.logical_and(torch.logical_or(mask_lb_1, mask_lb_2),
                                          torch.logical_and(torch.logical_or(mask_ub_1, mask_ub_2),
                                                            self.sigmoid_like_mask))

        self.mask_both = torch.logical_xor(self.sigmoid_like_mask,
                                           torch.logical_or(self.mask_neg, self.mask_pos))

        self.convex_concave = self.d2_act_func(lb) >= 0

    def generate_d_lower_upper(self, lower, upper):
        # Indices of neurons with input upper bound >=0, whose optimal slope to lower bound the function was pre-computed.
        # Note that for neurons with also input lower bound >=0, they will be masked later.
        k_tensor = torch.floor(upper / (2 * torch.pi))
        upper_clamped = upper - k_tensor * (2 * torch.pi)
        case1_mask = torch.logical_and(upper_clamped >= 0, upper_clamped <= torch.pi / 2)
        upper_clamped_new = upper_clamped.clamp(min=0, max=torch.pi / 2)
        index = torch.max(
            torch.zeros(upper.numel(), dtype=torch.long, device=upper.device),
            (upper_clamped_new / self.step_pre).to(torch.long).reshape(-1)
        ) + 1
        # Lookup the lower bound slope from the pre-computed table.
        d_lower = (torch.index_select(self.d_lower, 0, index).view(lower.shape)
                   + k_tensor * 2 * torch.pi) * case1_mask

        case2_mask = torch.logical_and(upper_clamped >= torch.pi, upper_clamped <= 3 * torch.pi / 2)
        upper_clamped_new = upper_clamped.clamp(min=torch.pi, max=3 * torch.pi / 2)
        index = torch.max(
            torch.zeros(upper.numel(), dtype=torch.long, device=upper.device),
            ((torch.pi - upper_clamped_new) / -self.step_pre).to(torch.long).reshape(-1)
        ) + 1
        # Lookup the lower bound slope from the pre-computed table.
        d_upper = (torch.pi - torch.index_select(self.d_upper, 0, index).view(lower.shape)
                   + k_tensor * 2 * torch.pi) * case2_mask

        # Indices of neurons with lower bound <=0, whose optimal slope to upper bound the function was pre-computed.
        k_tensor = torch.floor(lower / (2 * torch.pi))
        lower_clamped = lower - k_tensor * (2 * torch.pi)
        case3_mask = torch.logical_and(lower_clamped >= 3 * torch.pi / 2, lower_clamped <= 2 * torch.pi)
        lower_clamped_new = lower_clamped.clamp(min=(3 * torch.pi / 2), max=2 * torch.pi)
        index = torch.max(
            torch.zeros(lower.numel(), dtype=torch.long, device=lower.device),
            ((lower_clamped_new - 2 * torch.pi) / -self.step_pre).to(torch.long).reshape(-1)
        ) + 1
        d_upper += (torch.index_select(self.d_upper, 0, index).view(upper.shape)
                    + (k_tensor + 1) * 2 * torch.pi) * case3_mask

        case4_mask = torch.logical_and(lower_clamped >= torch.pi / 2, lower_clamped <= torch.pi)
        lower_clamped_new = lower_clamped.clamp(min=(torch.pi / 2), max=3 * torch.pi)
        index = torch.max(
            torch.zeros(lower.numel(), dtype=torch.long, device=lower.device),
            ((torch.pi - lower_clamped_new) / self.step_pre).to(torch.long).reshape(-1)
        ) + 1
        d_lower += (torch.pi - torch.index_select(self.d_lower, 0, index).view(upper.shape)
                    + k_tensor * 2 * torch.pi) * case4_mask
        return d_lower, d_upper

    @staticmethod
    def arcsin(c):
        """Arcsin with gradient fixes.

        arcsin(-1) and arcsin(1) have pathological gradients and should be avoided.
        """
        if c.min() > -1 and c.max() < 1:
            return torch.arcsin(c)
        c_ = c.clone()
        mask_neg = c == -1
        mask_pos = c == 1
        c_[mask_neg] = 0
        c_[mask_pos] = 0
        ret = torch.arcsin(c_)
        ret[mask_neg] = -torch.pi / 2
        ret[mask_pos] = torch.pi / 2
        return ret

    @staticmethod
    def get_intersection(start, end, c, theta=0.):
        """Get the number of intersections between y = sin(x + theta) and y = c between start and end."""
        # Use arcsine to find the first 2 intersections.
        crossing1 = BoundSin.arcsin(c) - theta
        crossing2 = torch.pi - crossing1 - 2 * theta  # Problematic at exact 1/2 pi, but ok in our case (happens only when lb=ub).
        return BoundSin.n_crossing(start, end, crossing1) + BoundSin.n_crossing(start, end, crossing2)

    @staticmethod
    def n_crossing(start, end, s):
        """Check how many times we will encounter value s + k*2*pi within start and end for any integer k."""
        cycles = torch.floor((end - start) / (2 * torch.pi))  # Number of 2pi cycles.
        # Move s and end to the same 2 * pi cycle as start.
        dist = torch.floor((s - start) / (2 * torch.pi))
        real_s = s - dist * 2 * torch.pi
        real_end = end - cycles * 2 * torch.pi
        return (real_s >= start).to(s) * (real_s <= real_end).to(s) + cycles

    @staticmethod
    def check_bound(tangent_point, x):
        """Check whether the tangent line at tangent_point is a valid lower/upper bound for x."""
        # evaluate the value of the tangent line at x and see it is >= 0 or <=0.
        d = BoundSin.d_func(tangent_point)
        val = d * (x - tangent_point) + BoundSin.func(tangent_point)
        # We want a positive margin when finding a lower line, but as close to 0 as possible.
        # We want a negative margin when finding a upper line, but as close to 0 as possible.
        margin = BoundSin.func(x) - val
        return margin

    @staticmethod
    @torch.no_grad()
    def get_lower_left_bound(xl, steps=20):
        """Get a global lower bound given lower bound on x. Return slope and intercept."""
        dtype = xl.dtype
        # Constrain xl into the -0.5 pi to 1.5 pi region.
        cycles = torch.floor((xl + 0.5 * torch.pi) / (2 * torch.pi)) * (2 * torch.pi)
        xl = xl - cycles
        use_tangent_line = (xl >= torch.pi).to(dtype)
        # Case 1: xl > pi, Lower tangent line is the only possible lower bound.
        # Case 2: Binary search needed. Testing from another tangent endpoint in [pi, 1.5*pi]. It must be in this region.
        left = torch.pi * torch.ones_like(xl)
        # The right end guarantees the margin > 0 because it is basically a IBP lower bound (-1).
        right = (1.5 * torch.pi) * torch.ones_like(xl)
        last_right = right.clone()
        for _ in range(steps):
            mid = (left + right) / 2.
            margin = BoundSin.check_bound(mid, xl)
            pos_mask = (margin > 0).to(dtype)  # We want to margin > 0 but at small as possible.
            neg_mask = 1.0 - pos_mask
            right = mid * pos_mask + right * neg_mask  # We have positive margin, reduce right hand side.
            last_right = mid * pos_mask + last_right * neg_mask  # Always sound, since the margin is positive.
            left = mid * neg_mask + left * pos_mask
        d = xl * use_tangent_line + last_right * (1. - use_tangent_line)
        # Return slope and bias.
        return [d, cycles]

    @staticmethod
    @torch.no_grad()
    def get_upper_left_bound(xl, steps=20):
        """Get a global upper bound given lower bound on x. Return slope and intercept."""
        dtype = xl.dtype
        # Constrain xl into the -0.5 pi to 1.5 pi region.
        cycles = torch.floor((xl - 0.5 * torch.pi) / (2 * torch.pi)) * (2 * torch.pi)
        xl = xl - cycles
        use_tangent_line = (xl >= 2.0 * torch.pi).to(dtype)
        # Case 1: xl > pi, Lower tangent line is the only possible lower bound.
        # Case 2: Binary search needed. Testing from another tangent endpoint in [pi, 1.5*pi]. It must be in this region.
        left = (2.0 * torch.pi) * torch.ones_like(xl)
        # The right end guarantees the margin > 0 because it is basically a IBP lower bound (-1).
        right = (2.5 * torch.pi) * torch.ones_like(xl)
        last_right = right.clone()
        for _ in range(steps):
            mid = (left + right) / 2.
            margin = BoundSin.check_bound(mid, xl)
            pos_mask = (margin > 0).to(dtype)  # We want to margin < 0 but at small as possible.
            neg_mask = 1.0 - pos_mask
            right = mid * neg_mask + right * pos_mask  # We have positive margin, reduce right hand side.
            last_right = mid * neg_mask + last_right * pos_mask  # Always sound, since the margin is positive.
            left = mid * pos_mask + left * neg_mask
        d = xl * use_tangent_line + last_right * (1. - use_tangent_line)
        # Return slope and bias.
        return [d, cycles]

    @staticmethod
    @torch.no_grad()
    def get_lower_right_bound(xu, steps=20):
        """Get a global lower bound given upper bound on x. Return slope and intercept."""
        # Constrain xu into the -0.5 pi to 1.5 pi region.
        cycles = torch.floor((xu + 0.5 * torch.pi) / (2 * torch.pi)) * (2 * torch.pi)
        xu = xu - cycles
        d, _ = BoundSin.get_lower_left_bound(torch.pi - xu, steps)
        return [3 * torch.pi - d, cycles - 2 * torch.pi]

    @staticmethod
    @torch.no_grad()
    def get_upper_right_bound(xu, steps=20):
        """Get a global upper bound given upper bound on x. Return slope and intercept."""
        # Constrain xu into the 0.5 pi to 2.5 pi region.
        cycles = torch.floor((xu - 0.5 * torch.pi) / (2 * torch.pi)) * (2 * torch.pi)
        xu = xu - cycles
        d, _ = BoundSin.get_upper_left_bound(3 * torch.pi - xu, steps)
        return [5 * torch.pi - d, cycles - 2 * torch.pi]

    def get_bound_tb(self, lb, ub):
        """Find lower or upper bounds from lookup table."""
        lower, upper = lb, ub
        step = 2 * torch.pi / (BoundSin.n_table_entries - 1)
        # Move to 0 to 2 pi region.
        lb_cycles = torch.floor(lb / (2 * torch.pi)) * (2 * torch.pi)
        lb = torch.clamp(lb - lb_cycles, min=0, max=2 * torch.pi)
        ub_cycles = torch.floor(ub / (2 * torch.pi)) * (2 * torch.pi)
        ub = torch.clamp(ub - ub_cycles, min=0, max=2 * torch.pi)
        # Find the indice within the lookup table from 0 - 2pi.
        indices_lb = lb.div(step).long()
        indices_ub = ub.div(step).long()
        tangent_left_lower = self.xl_lower_tb[0][indices_lb]
        tangent_left_upper = self.xl_upper_tb[0][indices_lb]
        tangent_right_lower = self.xu_lower_tb[0][indices_ub]
        tangent_right_upper = self.xu_upper_tb[0][indices_ub]
        if self.opt_stage in ['opt', 'reuse']:
            if not hasattr(self, 'alpha'):
                # Raise an error if alpha is not created.
                self._no_bound_parameters()
            ns = self._start

            self.alpha[ns].data[8:10, :] = torch.min(
                torch.max(self.alpha[ns][8:10, :], tangent_left_lower), tangent_right_lower)
            self.alpha[ns].data[10:12, :] = torch.min(
                torch.max(self.alpha[ns][10:12, :], tangent_left_upper), tangent_right_upper)
            tangent_lower = self.alpha[ns][8:10, :]
            tangent_upper = self.alpha[ns][10:12, :]
        else:
            # add cycles to optimizable tangent region
            unfolded_left_lower = (tangent_left_lower +
                self.xl_lower_tb[1][indices_lb] + lb_cycles)
            left_lower_ends = 1.5*torch.pi + self.xl_lower_tb[1][indices_lb] + lb_cycles
            unfolded_right_lower = (tangent_right_lower +
                self.xu_lower_tb[1][indices_ub] + ub_cycles)
            right_lower_ends = 1.5*torch.pi + self.xu_lower_tb[1][indices_ub] + ub_cycles
            mid = (lower + upper) / 2

            leftmost_mask = torch.logical_and(mid < unfolded_left_lower,
                unfolded_left_lower <= upper)
            left_range_mask = torch.logical_and(mid >= unfolded_left_lower,
                mid < left_lower_ends)
            inbetween_mask = torch.logical_and(mid >= left_lower_ends,
                mid < right_lower_ends)
            rightmost_mask = torch.logical_and(mid >= unfolded_right_lower,
                unfolded_right_lower >= lower)
            right_range_mask = torch.logical_and(~left_range_mask, torch.logical_and(mid >= right_lower_ends,
                mid < unfolded_right_lower))

            tangent_lower = (
                leftmost_mask * tangent_left_lower
                + left_range_mask * (
                    mid - self.xl_lower_tb[1][indices_lb] - lb_cycles)
                + inbetween_mask.to(mid.dtype) * (1.5 * torch.pi)
                + rightmost_mask * tangent_right_lower
                + right_range_mask * (
                    mid - self.xu_lower_tb[1][indices_ub] - ub_cycles))

            unfolded_left_upper = (tangent_left_upper +
                self.xl_upper_tb[1][indices_lb] + lb_cycles)
            left_upper_ends = 2.5*torch.pi + self.xl_upper_tb[1][indices_lb] + lb_cycles
            unfolded_right_upper = (tangent_right_upper +
                self.xu_upper_tb[1][indices_ub] + ub_cycles)
            right_upper_ends = 2.5*torch.pi + self.xu_upper_tb[1][indices_ub] + ub_cycles
            mid = (lower + upper) / 2

            leftmost_mask = torch.logical_and(mid < unfolded_left_upper,
                unfolded_left_upper <= upper)
            left_range_mask = torch.logical_and(mid >= unfolded_left_upper,
                mid < left_upper_ends)
            inbetween_mask = torch.logical_and(mid >= left_upper_ends,
                mid < right_upper_ends)
            rightmost_mask = torch.logical_and(mid >= unfolded_right_upper,
                unfolded_right_upper >= lower)
            right_range_mask = torch.logical_and(~left_range_mask, torch.logical_and(mid >= right_upper_ends,
                mid < unfolded_right_upper))

            tangent_upper = (
                leftmost_mask * tangent_left_upper
                + left_range_mask * (
                    mid - self.xl_upper_tb[1][indices_lb] - lb_cycles)
                + inbetween_mask.to(mid.dtype) * (2.5 * torch.pi)
                + rightmost_mask * tangent_right_upper
                + right_range_mask * (
                    mid - self.xu_upper_tb[1][indices_ub] - ub_cycles))

            if self.opt_stage == 'init':
                ns = self._start
                self.tp_lower_init[ns] = tangent_lower.detach()
                self.tp_upper_init[ns] = tangent_upper.detach()

        d_lower = BoundSin.d_func(tangent_lower)
        b_lower = BoundSin.func(tangent_lower) - d_lower * (tangent_lower +
                    torch.where(tangent_lower <= 1.5*torch.pi,
                        self.xl_lower_tb[1][indices_lb] + lb_cycles,
                        self.xu_lower_tb[1][indices_ub] + ub_cycles))
        d_upper = BoundSin.d_func(tangent_upper)
        b_upper = BoundSin.func(tangent_upper) - d_upper * (tangent_upper +
                    torch.where(tangent_upper <= 2.5*torch.pi,
                        self.xl_upper_tb[1][indices_lb] + lb_cycles,
                        self.xu_upper_tb[1][indices_ub] + ub_cycles))
        return d_lower, b_lower, d_upper, b_upper

    def forward(self, x):
        return torch.sin(x)

    def interval_propagate(self, *v):
        # Check if a point is in [l, u], considering the 2pi period
        def check_crossing(ll, uu, point):
            return ((((uu - point) / (2 * torch.pi)).floor()
                     - ((ll - point) / (2 * torch.pi)).floor()) > 0).to(h_Ls.dtype)
        h_L, h_U = v[0].lower, v[0].upper
        h_Ls, h_Us = self.forward(h_L), self.forward(h_U)
        # If crossing pi/2, then max is fixed 1.0
        max_mask = check_crossing(h_L, h_U, self.ibp_max_point)
        # If crossing pi*3/2, then min is fixed -1.0
        min_mask = check_crossing(h_L, h_U, self.ibp_min_point)
        ub = torch.max(h_Ls, h_Us)
        ub = max_mask + (1 - max_mask) * ub
        lb = torch.min(h_Ls, h_Us)
        lb = - min_mask + (1 - min_mask) * lb
        return Interval(lb, ub)

    def bound_relax_branch(self, lb, ub):
        dtype = lb.dtype

        ub = torch.max(ub, lb + 1e-8)

        # Case 1: Connect the two points as a line
        sub = self.func(ub)
        slb = self.func(lb)
        mid = (sub + slb) / 2.
        smid = self.func((ub + lb) / 2)
        gap = smid - mid

        case1_line_slope = (sub - slb) / (ub - lb).clamp(min=1e-10)
        case1_line_bias = slb - case1_line_slope * lb
        # Check if there are crossings between the line and the sin function.
        grad_crossings = self.get_intersection(lb, ub, case1_line_slope, theta=0.5 * torch.pi)
        # If there is no crossing, then we can connect the two points together as a lower/upper bound.
        use_line = grad_crossings == 1
        # Connected line is the upper bound.
        upper_use_line = torch.logical_and(gap < 0, use_line)
        # Connected line is the lower bound.
        lower_use_line = torch.logical_and(gap >= 0, use_line)

        # Case 2: we will try the global lower/upper bounds at lb and ub.
        # For the points and lb and ub, we can construct both lower and upper bounds.
        (case_2_lower_slope, case_2_lower_bias,
            case_2_upper_slope, case_2_upper_bias) = self.get_bound_tb(lb, ub)

        # Finally, choose between case 1 and case 2.
        lower_use_line = lower_use_line.to(dtype)
        not_lower_use_line = 1. - lower_use_line
        upper_use_line = upper_use_line.to(dtype)
        not_upper_use_line = 1. - upper_use_line
        lower_slope = lower_use_line * case1_line_slope + not_lower_use_line * case_2_lower_slope
        lower_bias = lower_use_line * case1_line_bias + not_lower_use_line * case_2_lower_bias
        upper_slope = upper_use_line * case1_line_slope + not_upper_use_line * case_2_upper_slope
        upper_bias = upper_use_line * case1_line_bias + not_upper_use_line * case_2_upper_bias
        return lower_slope, lower_bias, upper_slope, upper_bias


class BoundCos(BoundSin):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.activation_name = 'cos'
        self.ibp_max_point = 0.0
        self.ibp_min_point = torch.pi

    def forward(self, x):
        return torch.cos(x)

    def bound_relax(self, x, init=False, dim_opt=None):
        # cos(x)=sin(x+pi/2). A shifted line k*z+b becomes k*x+(b+k*pi/2),
        # preserving its bounding inequality and its slope.
        half_pi = 0.5 * torch.pi
        x_shifted = SimpleNamespace()
        x_shifted.lower = x.lower + half_pi
        x_shifted.upper = x.upper + half_pi
        super().bound_relax(x_shifted, init=init, dim_opt=dim_opt)
        self.lb = self.lb + self.lw * half_pi
        self.ub = self.ub + self.uw * half_pi


class BoundSec(BoundActivation):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.ibp_intermediate = True

    def forward(self, x):
        return 1. / torch.cos(x)

    @staticmethod
    def _check_supported_domain(lower, upper):
        first_pole_index = torch.ceil(
            (lower - 0.5 * torch.pi) / torch.pi)
        first_pole = 0.5 * torch.pi + first_pole_index * torch.pi
        if (first_pole <= upper).any():
            raise OperatorDomainError(
                'sec',
                'pre-activation bounds cross a pole; split the input interval')
        if (lower <= -torch.pi / 2).any() or (upper >= torch.pi / 2).any():
            raise OperatorCapabilityError(
                'sec',
                'bound propagation is implemented only within (-pi/2, pi/2)')

    def bound_relax(self, x, init=False):
        self._check_supported_domain(x.lower, x.upper)

        x_L = x.lower
        x_U = x.upper
        y_L = self.forward(x_L)
        y_U = self.forward(x_U)
        mask_close = x_U - x_L < 1e-8
        upper_k = torch.where(
            mask_close,
            y_L * torch.tan(x_L),
            (y_U - y_L) / (x_U - x_L).clamp(min=1e-8)
        )
        self.uw = upper_k
        self.ub = -upper_k * x_L + y_L

        mid = (x_L + x_U) / 2
        y_mid = self.forward(mid)
        lower_k = y_mid * torch.tan(mid)
        self.lw = lower_k
        self.lb = -lower_k * mid + y_mid

    def interval_propagate(self, *v):
        h_L, h_U = v[0].lower, v[0].upper
        self._check_supported_domain(h_L, h_U)
        y_L = self.forward(h_L)
        y_U = self.forward(h_U)
        lower = (h_U < 0) * (y_U - 1) + (h_L > 0) * (y_L - 1) + 1
        upper = torch.max(y_L, y_U)
        return Interval(lower, upper)


class SinGradOp(Function):
    @staticmethod
    def symbolic(_, x):
        return _.op('grad::Sin', x)

    @staticmethod
    def forward(ctx, input):
        return torch.cos(input)


class CosGradOp(Function):
    @staticmethod
    def symbolic(_, x):
        return _.op('grad::Cos', x)

    @staticmethod
    def forward(ctx, input):
        return -torch.sin(input)


class TanhGradOp(Function):
    @staticmethod
    def symbolic(_, x):
        return _.op('grad::Tanh', x)

    @staticmethod
    def forward(ctx, input):
        return 1 - torch.tanh(input)**2
