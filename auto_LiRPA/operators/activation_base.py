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
""" Activation operators or other unary nonlinear operators"""
import torch
from torch import Tensor
from collections import OrderedDict
from .base import *
from .clampmult import multiply_by_A_signs

torch._C._jit_set_profiling_executor(False)
torch._C._jit_set_profiling_mode(False)


def secant_slope(lower, upper, lower_value, upper_value):
    """Return endpoint secant slopes, using a constant line for point intervals.

    Positive widths are used unchanged so the secant passes through both
    endpoints. Equal endpoints have equal function values and a zero slope.
    """
    width = upper - lower
    denominator = torch.where(width == 0, 1., width)
    return (upper_value - lower_value) / denominator


class BoundActivation(Bound):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.requires_input_bounds = [0]
        self.use_default_ibp = True
        # "core" region of input where precomputation can be done
        self.range_l = -10
        self.range_u = 10

    def _init_masks(self, x):
        self.mask_pos = x.lower >= 0
        self.mask_neg = x.upper <= 0
        self.mask_both = torch.logical_not(torch.logical_or(self.mask_pos, self.mask_neg))

    def init_linear_relaxation(self, x):
        self._init_masks(x)
        self.lw = torch.zeros_like(x.lower)
        self.lb = self.lw.clone()
        self.uw = self.lw.clone()
        self.ub = self.lw.clone()

    def add_linear_relaxation(self, mask, type, k, x0, y0=None):
        if y0 is None:
            y0 = self.forward(x0)

        if type == 'lower':
            w_out, b_out = self.lw, self.lb
        else:
            w_out, b_out = self.uw, self.ub

        if mask is None:
            if isinstance(k, Tensor) and k.ndim > 0:
                w_out[:] = k
            else:
                w_out.fill_(k)
        else:
            w_out[..., mask] = (k[..., mask].to(w_out) if isinstance(k, Tensor)
                                else k)

        if (not isinstance(x0, Tensor) and x0 == 0
                and not isinstance(y0, Tensor) and y0 == 0):
            pass
        else:
            b = -x0 * k + y0
            if mask is None:
                if b.ndim > 0:
                    b_out[:] = b
                else:
                    b_out.fill_(b)
            else:
                b_out[..., mask] = b[..., mask]

    def bound_relax(self, x, init=False):
        return not_implemented_op(self, 'bound_relax')

    def bound_backward(self, last_lA, last_uA, x, reduce_bias=True, **kwargs):
        self.bound_relax(x, init=True)

        def _bound_oneside(last_A, sign=-1):
            if last_A is None:
                return None, 0
            if sign == -1:
                w_pos, b_pos, w_neg, b_neg = (
                    self.lw.unsqueeze(0), self.lb.unsqueeze(0),
                    self.uw.unsqueeze(0), self.ub.unsqueeze(0))
            else:
                w_pos, b_pos, w_neg, b_neg = (
                    self.uw.unsqueeze(0), self.ub.unsqueeze(0),
                    self.lw.unsqueeze(0), self.lb.unsqueeze(0))
            w_pos = maybe_unfold_patches(w_pos, last_A)
            w_neg = maybe_unfold_patches(w_neg, last_A)
            b_pos = maybe_unfold_patches(b_pos, last_A)
            b_neg = maybe_unfold_patches(b_neg, last_A)
            if self.batch_dim == 0:
                _A, _bias = multiply_by_A_signs(
                    last_A, w_pos, w_neg, b_pos, b_neg,
                    reduce_bias=reduce_bias,
                    patches_padding_pos_masked=self.get_bound_opt(
                        'clampmult_patches_padding_pos_masked', False))
            elif self.batch_dim == -1:
                # FIXME: why this is different from above?
                assert reduce_bias
                mask = torch.gt(last_A, 0.).to(dtype=last_A.dtype)
                _A = last_A * (mask * w_pos.unsqueeze(1) +
                               (1 - mask) * w_neg.unsqueeze(1))
                _bias = last_A * (mask * b_pos.unsqueeze(1) +
                                  (1 - mask) * b_neg.unsqueeze(1))
                if _bias.ndim > 2:
                    _bias = torch.sum(_bias, dim=list(range(2, _bias.ndim)))
            else:
                raise NotImplementedError

            return _A, _bias

        lA, lbias = _bound_oneside(last_lA, sign=-1)
        uA, ubias = _bound_oneside(last_uA, sign=+1)

        return [(lA, uA)], lbias, ubias

    @staticmethod
    @torch.jit.script
    def bound_forward_w(
            relax_lw: Tensor, relax_uw: Tensor, x_lw: Tensor, x_uw: Tensor, dim: int):
        lw = (relax_lw.unsqueeze(dim).clamp(min=0) * x_lw +
              relax_lw.unsqueeze(dim).clamp(max=0) * x_uw)
        uw = (relax_uw.unsqueeze(dim).clamp(max=0) * x_lw +
              relax_uw.unsqueeze(dim).clamp(min=0) * x_uw)
        return lw, uw

    @staticmethod
    @torch.jit.script
    def bound_forward_b(
            relax_lw: Tensor, relax_uw: Tensor, relax_lb: Tensor,
            relax_ub: Tensor, x_lb: Tensor, x_ub: Tensor):
        lb = relax_lw.clamp(min=0) * x_lb + relax_lw.clamp(max=0) * x_ub + relax_lb
        ub = relax_uw.clamp(max=0) * x_lb + relax_uw.clamp(min=0) * x_ub + relax_ub
        return lb, ub

    def bound_forward(self, dim_in, x):
        self.bound_relax(x, init=True)

        assert (x.lw is None) == (x.uw is None)

        dim = 1 if self.lw.ndim > 0 else 0

        if x.lw is not None:
            lw, uw = BoundActivation.bound_forward_w(
                self.lw, self.uw, x.lw, x.uw, dim)
        else:
            lw = uw = None
        lb, ub = BoundActivation.bound_forward_b(
            self.lw, self.uw, self.lb, self.ub, x.lb, x.ub)

        return LinearBound(lw, lb, uw, ub)

    def bound_dynamic_forward(self, *x, max_dim=None, offset=0):
        """Dynamic forward mode for a one-input activation, by its same-slope relaxation.

        The parallel lines `k t + lb <= f(t) <= k t + ub` become `f(t) = k t + v + r w`
        with `v = (lb + ub) / 2`, `r = (ub - lb) / 2` and one new variable `w` in
        [-1, 1] per neuron, laid out in `dynamic_variable_ranges` as in BoundRelu.
        """
        if len(x) != 1:
            raise NotImplementedError(
                f'bound_dynamic_forward is not implemented for {self}.')
        x = x[0]
        if x.lower is None or x.upper is None:
            raise ValueError(f'{self}: dynamic forward needs bounds of the input.')
        supports = getattr(self, '_supports_same_slope', None)
        if supports is None or not supports():
            raise NotImplementedError(
                f'{self}: dynamic forward needs a same-slope relaxation.')
        lower, upper = x.lower, x.upper
        batch, shape = lower.shape[0], lower.shape[1:]
        count = lower[0].numel()

        # 1. The same-slope relaxation without alpha; same_slope is set on this node only,
        # for this call.
        options = self.bound_opts
        stage = getattr(self, 'opt_stage', None)
        try:
            if stage is not None:
                self.opt_stage = None
            self.bound_opts = {**(options if isinstance(options, dict) else {}),
                               'same_slope': True}
            self.bound_relax(x, init=True)
        except OperatorCapabilityError as error:
            raise NotImplementedError(
                f'{self}: dynamic forward needs a same-slope relaxation.') from error
        finally:
            self.bound_opts = options
            if stage is not None:
                self.opt_stage = stage
        lw, lb, uw, ub = (
            torch.broadcast_to(value, lower.shape)
            for value in (self.lw, self.lb, self.uw, self.ub))
        if not torch.equal(lw, uw):
            raise NotImplementedError(
                f'{self}: the same-slope relaxation did not give parallel lines.')
        k, v, r = lw, (lb + ub) / 2, (ub - lb) / 2

        # 2. The columns of this node in the shared layout of the variables.
        ranges = x.dynamic_variable_ranges
        if self.name not in ranges:
            ranges[self.name] = (
                max(start + size for start, size in ranges.values()), count)
        start, count = ranges[self.name]
        assert x.tot_dim <= start

        # 3. k times the input form, in the slice of columns [offset, end) (None: all columns);
        # variables of other branches get zero coefficients.
        end = start + count if max_dim is None else offset + max_dim
        weight = k.unsqueeze(1) * x.lw
        padding = min(end, start) - (offset + weight.shape[1])
        if padding > 0:
            weight = torch.cat(
                [weight, weight.new_zeros(batch, padding, *shape)], dim=1)
        # 4. This node's variables in the slice: variable i is r_i on neuron i.
        first = max(offset, start) - start
        last = min(end, start + count) - start
        if last > first:
            index = torch.arange(first, last, device=r.device)
            new = r.new_zeros(batch, last - first, count)
            new[:, index - first, index] = r.reshape(batch, count)[:, index]
            weight = torch.cat([weight, new.reshape(batch, last - first, *shape)], dim=1)
        bias = k * x.lb + v
        return LinearBound(weight, bias, weight, bias, tot_dim=start + count)

    def interval_propagate(self, *v):
        h_L, h_U = v[0].lower, v[0].upper
        return Interval(self.forward(h_L), self.forward(h_U))

    def get_split_mask(self, lower, upper, input_index):
        """Return a mask to indicate if each neuron potentially needs a split.

        0: Stable (linear) neuron; 1: unstable (nonlinear) neuron.
        """
        return torch.ones_like(lower, dtype=torch.bool)

    # Return heuristic to select which neuron should use constraints_solving concretization
    def compute_bound_improvement_heuristics(self, lower, upper):
        """Return a heuristic score for each lower-upper bound pair.
        It indicates the possible bound improvement for each neuron.
        We will then choose if a neuron's bound needs further tightened based on the heuristic.
        """
        return (-lower * upper).clamp(min=0)

    def get_unstable_mask(self, lower, upper):
        """Return a mask to indicate if each neuron is unstable.
            Here we mark all the neurons as stable by default.

        0: Stable (linear) neuron; 1: unstable (nonlinear) neuron.
        """
        return torch.ones_like(lower, dtype=torch.bool)

class BoundOptimizableActivation(BoundActivation):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        if 'optimize_bound_args' not in self.options:
            self.options['optimize_bound_args'] = {}
        self.optimizable = True
        # Stages:
        #   * `init`: initializing parameters
        #   * `opt`: optimizing parameters
        #   * `reuse`: not optimizing parameters but reuse saved values
        # If `None`, it means activation optimization is currently not used.
        self.opt_stage = None
        self.alpha = OrderedDict()
        # Save patch sizes during bound_backward() for each output_node.
        self.patch_size = {}
        # A torch.bool mask of shape Tensor([batch_size]) that conditions the
        # sample of alpha and beta to update
        # If set to None, update all samples
        # If not None, select those corresponding to 1 to update

    def opt_init(self):
        """Enter the stage for initializing bound optimization. Optimized bounds
        are not used in this stage."""
        self.opt_stage = 'init'

    def opt_start(self):
        """Start optimizing bounds."""
        self.opt_stage = 'opt'

    def opt_reuse(self):
        """ Reuse optimizing bounds """
        self.opt_stage = 'reuse'

    def opt_no_reuse(self):
        """ Finish reusing optimized bounds """
        if self.opt_stage == 'reuse':
            self.opt_stage = None

    def opt_end(self):
        """ End optimizing bounds """
        self.opt_stage = None

    def clip_alpha(self):
        pass

    def init_opt_parameters(self, start_nodes):
        """ start_nodes: a list of starting nodes [(node, size)] during
        CROWN backward bound propagation"""
        self.alpha = OrderedDict()
        for start_node in start_nodes:
            ns, size_s = start_node[:2]
            # TODO do not give torch.Size
            if isinstance(size_s, (torch.Size, list, tuple)):
                size_s = prod(size_s)
            self.alpha[ns] = self._init_opt_parameters_impl(size_s, name_start=ns)

    def _init_opt_parameters_impl(self, size_spec, name_start=None):
        """Implementation of init_opt_parameters for each start_node."""
        raise NotImplementedError

    def init_linear_relaxation(self, x, dim_opt=None):
        self._init_masks(x)
        # The first dimension of size 2 is used for lA and uA respectively,
        # when computing intermediate bounds.
        if self.opt_stage in ['opt', 'reuse'] and dim_opt is not None:
            # For optimized bounds, we have independent lw for each output
            # dimension for bound optimization.
            # If the output layer is a fully connected layer, len(dim_opt) = 1.
            # If the output layer is a conv layer, len(dim_opt) = 3 but we only
            # use the out_c dimension to create slopes/bias.
            # Variables are shared among out_h, out_w dimensions so far.
            if isinstance(dim_opt, int):
                dim = dim_opt
            elif isinstance(dim_opt, torch.Size):
                dim = prod(dim_opt)
            else:
                dim = dim_opt[0]
            self.lw = torch.zeros(2, dim, *x.lower.shape).to(x.lower)
        else:
            # Without optimized bounds, the lw, lb (slope, biase) etc only
            # depend on intermediate layer bounds,
            # and are shared among different output dimensions.
            self.lw = torch.zeros_like(x.lower)
        self.lb = self.lw.clone()
        self.uw = self.lw.clone()
        self.ub = self.lw.clone()

    def bound_relax(self, x, init=False, dim_opt=None):
        return not_implemented_op(self, 'bound_relax')

    def bound_backward(self, last_lA, last_uA, x, start_node=None,
                       start_shape=None, reduce_bias=True, **kwargs):
        self._start = start_node.name
        if self.opt_stage not in ['opt', 'reuse']:
            last_A = last_lA if last_lA is not None else last_uA
            # Returned [(lA, uA)], lbias, ubias
            As, lbias, ubias = super().bound_backward(
                last_lA, last_uA, x, reduce_bias=reduce_bias)
            if isinstance(last_A, Patches):
                lA, uA = As[0]
                A_prod = (lA if lA is not None else uA).patches
                # FIXME: Unify this function with BoundReLU
                # Save the patch size, which will be used in init_slope() to
                # determine the number of optimizable parameters.
                if start_node is not None:
                    if last_A.unstable_idx is not None:
                        # Sparse patches, we need to construct the full patch size:
                        # (out_c, batch, out_h, out_w, c, h, w).
                        self.patch_size[start_node.name] = [
                            last_A.output_shape[1], A_prod.size(1),
                            last_A.output_shape[2], last_A.output_shape[3],
                            A_prod.size(-3), A_prod.size(-2), A_prod.size(-1)]
                    else:
                        # Regular patches.
                        self.patch_size[start_node.name] = A_prod.size()
            return As, lbias, ubias
        assert self.batch_dim == 0

        self.bound_relax(x, init=True, dim_opt=start_shape)

        def _bound_oneside(last_A, sign=-1):
            if last_A is None:
                return None, 0
            if sign == -1:
                w_pos, b_pos, w_neg, b_neg = self.lw[0], self.lb[0], self.uw[0], self.ub[0]
            else:
                w_pos, b_pos, w_neg, b_neg = self.uw[1], self.ub[1], self.lw[1], self.lb[1]
            w_pos = maybe_unfold_patches(w_pos, last_A)
            w_neg = maybe_unfold_patches(w_neg, last_A)
            b_pos = maybe_unfold_patches(b_pos, last_A)
            b_neg = maybe_unfold_patches(b_neg, last_A)
            unstable_idx = kwargs.get('unstable_idx', None)
            if unstable_idx is not None and isinstance(last_A, Tensor):
                if isinstance(unstable_idx, tuple):
                    # Matrix rows follow the start node's channel/row/column order.
                    channels, rows, columns = unstable_idx
                    height, width = start_node.output_shape[-2:]
                    unstable_idx = (channels * height + rows) * width + columns
                assert isinstance(unstable_idx, Tensor) and unstable_idx.ndim == 1
                # A singleton spec axis broadcasts a shared relaxation.
                w_pos, w_neg, b_pos, b_neg = (
                    value if value.shape[0] == 1 else self.non_deter_index_select(
                        value, index=unstable_idx, dim=0)
                    for value in (w_pos, w_neg, b_pos, b_neg))
            A_prod, _bias = multiply_by_A_signs(
                last_A, w_pos, w_neg, b_pos, b_neg,
                reduce_bias=reduce_bias,
                patches_padding_pos_masked=self.get_bound_opt(
                    'clampmult_patches_padding_pos_masked', False))
            return A_prod, _bias

        lA, lbias = _bound_oneside(last_lA, sign=-1)
        uA, ubias = _bound_oneside(last_uA, sign=+1)

        return [(lA, uA)], lbias, ubias

    def _no_bound_parameters(self):
        raise AttributeError('Bound parameters have not been initialized.'
                             'Please call `compute_bounds` with `method=CROWN-optimized`'
                             ' at least once.')

    def _transfer_alpha(self, alpha, device=None, dtype=None, non_blocking=False, require_grad=False):
        alpha = {spec_name: transfer(alpha_value, device=device, dtype=dtype, non_blocking=non_blocking).detach().requires_grad_(require_grad)
                    for spec_name, alpha_value in alpha.items()}
        return alpha

    def pop_alpha(self):
        """
        Return and clear the alpha data.

        This function aims to immediately make this object ready to bind other alpha data.
        """
        ret = self.alpha
        self.alpha = OrderedDict()
        return {"alpha": ret}

    def dump_alpha(self, device=None, dtype=None, non_blocking=False):
        """
        Dump alpha parameters to a dictionary.
        """
        return {'alpha': self._transfer_alpha(self.alpha, device=device, dtype=dtype, non_blocking=non_blocking, require_grad=False)}

    def restore_alpha(self, alpha, device=None, dtype=None, non_blocking=False):
        """
        Restore alpha parameters from a dictionary.
        """
        self.alpha = self._transfer_alpha(alpha['alpha'], device=device, dtype=dtype, non_blocking=non_blocking, require_grad=True)

    def drop_unused_alpha(self, keep_nodes):
        """
        Drop unused alpha parameters based on the keep_nodes.
        This function is not used in auto_LiRPA for now, but is used in alpha-beta-CROWN.
        """
        for spec_name in list(self.alpha.keys()):
            if spec_name not in keep_nodes:
                del self.alpha[spec_name]
