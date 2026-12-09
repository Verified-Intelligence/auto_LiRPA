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
""" HardTanh, the identity clipped to a band, as an optimizable activation."""
import torch
from .base import *
from .activation_base import BoundOptimizableActivation


class BoundHardTanh(BoundOptimizableActivation):
    """HardTanh bounds with adaptive alpha or fixed shared-slope CROWN lines."""

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.splittable = True
        self.activation_name = 'HardTanh'
        # A lower and an upper line, each for the lA and the uA direction.
        self.alpha_size = 4

    def _supports_same_slope(self):
        return True

    def forward(self, x, min_val, max_val):
        return F.hardtanh(x, min_val, max_val)

    def _require_constant_band(self):
        """Require fixed lower and upper clipping thresholds."""
        if self.is_input_perturbed(1) or self.is_input_perturbed(2):
            raise OperatorCapabilityError(
                self.activation_name,
                'bound propagation requires constant min_val and max_val')

    def bound_backward(self, last_lA, last_uA, x, min_val, max_val, **kwargs):
        """
        Absorb min_val and max_val, then defer to the generic path.
        They take no gradient, so each gets an empty slot in the returned A list.
        """
        # pylint: disable=unused-argument
        self._require_constant_band()
        As, lbias, ubias = super().bound_backward(last_lA, last_uA, x, **kwargs)
        return [As[0], (None, None), (None, None)], lbias, ubias

    def _relaxation_terms(self, x, min_val, max_val):
        """
        Both relaxation lines and the ratios used to seed alpha.

        A line is free where its own threshold falls inside the box, and
        rotates about that clip corner; otherwise f is linear over the box
        and the line is pinned to the chord. Each is returned as
        `(slope_min, slope_max, pivot)`: any slope in
        `[slope_min, slope_max]`, through the point `(pivot, pivot)`.
        """
        lower = x.lower.clamp(max=max_val)
        upper = x.upper.clamp(min=min_val)
        low_f, up_f = lower.clamp(min=min_val), upper.clamp(max=max_val)
        width = upper - lower
        # An exact box is represented by the constant line through its value.
        safe_width = torch.where(
            width > 0, width, torch.ones_like(width))
        chord = (up_f - low_f) / safe_width

        lower_free = (lower < min_val) & (upper > min_val)
        upper_free = (upper > max_val) & (lower < max_val)

        zero, one = torch.zeros_like(chord), torch.ones_like(chord)
        band = max_val - min_val
        lower_width = torch.where(
            lower_free, upper - min_val, torch.ones_like(width))
        upper_width = torch.where(
            upper_free, max_val - lower, torch.ones_like(width))

        lower_line = (
            torch.where(lower_free, zero, chord),
            torch.where(
                lower_free,
                torch.minimum(one, band / lower_width),
                chord),
            low_f)  # Already min_val wherever the lower line is free.
        upper_line = (
            torch.where(upper_free, zero, chord),
            torch.where(
                upper_free,
                torch.minimum(one, band / upper_width),
                chord),
            up_f)

        # Both options pick a fixed point of that interval, reproducing the
        # non-optimized relaxation. Only a free side reads its ratio.
        both_free = lower_free & upper_free
        if self.get_bound_opt('same_slope', False):
            # The chord slope lies in both intervals on every box, so it is
            # the slope the two lines share. A pinned line already takes it;
            # a free one reaches it at the chord over that line's own cap,
            # which is 1 unless the box crosses the far threshold too.
            return lower_line, upper_line, (
                torch.where(both_free, lower_width / safe_width, chord),
                torch.where(both_free, upper_width / safe_width, chord))
        # Adaptive mode takes the saturation line on the side containing the
        # box midpoint. With one free side, it switches at chord slope 1/2.
        dtype = chord.dtype
        halfway = (chord > 0.5).to(dtype)
        return lower_line, upper_line, (
            torch.where(both_free,
                        ((upper - min_val) > (min_val - lower)).to(dtype),
                        halfway),
            torch.where(both_free,
                        ((upper - max_val) < (max_val - lower)).to(dtype),
                        halfway))

    def bound_relax(self, x, init=False, dim_opt=None):
        """Assign fixed or optimized lower and upper relaxation lines."""
        self.require_finite_relaxation_bounds(x.lower, x.upper, operator='hardtanh')
        min_val, max_val = self.inputs[1].forward_value, self.inputs[2].forward_value
        lower_line, upper_line, seeds = self._relaxation_terms(x, min_val, max_val)
        lower_min, lower_max, lower_pivot = lower_line
        upper_min, upper_max, upper_pivot = upper_line

        if self.opt_stage in ['opt', 'reuse']:
            # Slots 0:2 are the lower line, 2:4 the upper; inside a pair index 0
            # serves lA and index 1 uA. The clamp keeps any alpha sound, also
            # under `reuse`, which never reaches clip_alpha.
            alpha = self.alpha[self._start]
            ratio_lower = alpha[0:2].clamp(0., 1.)
            ratio_upper = alpha[2:4].clamp(0., 1.)
        else:
            ratio_lower, ratio_upper = seeds

        # Each ratio picks a slope out of its line's interval.
        self.lw = lower_min + (lower_max - lower_min) * ratio_lower
        self.uw = upper_min + (upper_max - upper_min) * ratio_upper
        # Both lines pass through their pivot, so the bias follows the slope.
        self.lb = lower_pivot * (1. - self.lw)
        self.ub = upper_pivot * (1. - self.uw)

    def opt_init(self):
        # Independent lower and upper alpha slots do not preserve parallelism.
        if self.get_bound_opt('same_slope', False):
            raise OperatorCapabilityError(
                self.activation_name,
                'same-slope is unsupported with optimized bounds')
        super().opt_init()

    def _init_opt_parameters_impl(self, size_spec, **kwargs):
        """Seed alpha with the ratios the fixed relaxation uses."""
        # pylint: disable=unused-argument
        x = self.inputs[0]
        min_val, max_val = self.inputs[1].forward_value, self.inputs[2].forward_value
        *_, (ratio_lower, ratio_upper) = self._relaxation_terms(
            x, min_val, max_val)
        alpha = torch.empty(
            self.alpha_size, size_spec, *x.lower.shape,
            dtype=x.lower.dtype, device=x.lower.device)
        # The seeds broadcast over the leading slot and spec dimensions.
        alpha.data[0:2] = ratio_lower
        alpha.data[2:4] = ratio_upper
        return alpha

    def clip_alpha(self):
        # The free interval is folded into the slope interval, so alpha is a
        # plain ratio.
        for v in self.alpha.values():
            v.data.clamp_(0., 1.)

    def interval_propagate(self, *v):
        self._require_constant_band()
        h_L, h_U = v[0].lower, v[0].upper
        min_val = v[1].lower
        max_val = v[2].lower
        return Interval(
            self.forward(h_L, min_val, max_val),
            self.forward(h_U, min_val, max_val))
