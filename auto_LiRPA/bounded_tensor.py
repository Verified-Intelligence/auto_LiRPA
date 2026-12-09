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
import copy
import torch
import torch.nn as nn
from torch import Tensor
import torch._C as _C


class BoundedTensor(Tensor):
    """A model input together with its perturbation set ``ptb``.

    By default the bounded tensor is a new leaf holding ``x``'s data, so
    gradients of the bounds stop at it. With ``detach=False`` it is a view of
    ``x`` that keeps ``x``'s autograd history: gradients of the bounds with
    respect to the center reach the tensors ``x`` was computed from, also
    through ``clone()``. For
    example, ``BoundedTensor(w.t().expand(batch, *w.t().shape), ptb,
    detach=False)`` perturbs one copy of a weight ``w`` per sample while
    training still updates ``w``.
    """
    @staticmethod
    # We need to override the __new__ method since Tensor is a C class
    def __new__(cls, x, ptb=None, *args, detach=True, **kwargs):
        if isinstance(x, Tensor):
            if not detach:
                return x.as_subclass(cls)
            tensor = super().__new__(cls, [], *args, **kwargs)
            tensor.data = x.data
            tensor.requires_grad = x.requires_grad
            return tensor
        else:
            return super().__new__(cls, x, *args, **kwargs)

    def __init__(self, x, ptb=None, *, detach=True):  # pylint: disable=unused-argument
        self.ptb = ptb

    def __repr__(self):
        if hasattr(self, 'ptb') and self.ptb is not None:
            return '<BoundedTensor: {}, {}>'.format(super().__repr__(), self.ptb.__repr__())
        else:
            return '<BoundedTensor: {}, no ptb>'.format(super().__repr__())

    def clone(self, *args, **kwargs):
        # A leaf clones to a new leaf, as before. A bounded tensor with
        # autograd history (detach=False) keeps that history in the clone.
        return BoundedTensor(super().clone(*args, **kwargs),
                             copy.deepcopy(self.ptb), detach=self.is_leaf)

    def to(self, *args, **kwargs):
        """Move or cast the nominal value together with its input domain.

        Unconstrained Lp, L0 and affine inputs support conversion. Dtype casts
        define a domain in the target precision using ordinary tensor rounding.
        Other domains must be constructed at the target device and dtype;
        a no-op on their nominal tensor keeps the original bounded input.
        """
        return self._with_converted_domain(super().to(*args, **kwargs), *args, **kwargs)

    def _with_converted_domain(self, result, *args, **kwargs):
        # A subclass can add domain-defining tensors, so conversion is an
        # explicit opt-in by each concrete perturbation type.
        ptb = self.ptb
        if ptb is not None:
            hook = vars(type(ptb)).get('_copy_with_converted_inputs')
            kwargs.pop('memory_format', None)  # Layout applies to the nominal value.

            def convert(value, *, preserve_dtype=False):
                if not isinstance(value, Tensor):
                    return value
                if preserve_dtype:
                    return value.to(device=result.device, copy=kwargs.get('copy', False))
                return value.to(*args, **kwargs)

            ptb = NotImplemented if hook is None else hook(ptb, convert)
            if ptb is NotImplemented:
                if result is self:
                    return self
                raise NotImplementedError(
                    f'Construct {type(self.ptb).__name__} on the target device '
                    'and dtype for this input domain')
        converted = result.as_subclass(BoundedTensor)
        converted.ptb = ptb
        return converted

    def cpu(self, memory_format=torch.preserve_format):
        return self.to(device='cpu', memory_format=memory_format)

    def cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
        result = super().cuda(device, non_blocking, memory_format=memory_format)
        return self._with_converted_domain(result, device=result.device, non_blocking=non_blocking)

    def type(self, *args, **kwargs):
        """Query the tensor type or cast it together with its input domain."""
        result = super().type(*args, **kwargs)
        if isinstance(result, str):
            return result
        # The specification uses the native cast's resolved target and transfer flag.
        non_blocking = kwargs.get('non_blocking', kwargs.get('async', False))
        if len(args) > 1:
            non_blocking = args[1]
        return self._with_converted_domain(
            result, device=result.device, dtype=result.dtype,
            non_blocking=non_blocking)

    def type_as(self, other):
        """Cast to the reference tensor's dtype/device with the input domain."""
        return self.to(other)

    def double(self):
        return self.to(dtype=torch.float64)

    def float(self):
        return self.to(dtype=torch.float32)

    def half(self):
        return self.to(dtype=torch.float16)

    def bfloat16(self):
        return self.to(dtype=torch.bfloat16)

    @classmethod
    def _convert(cls, ret):
        if cls is Tensor:
            return ret

        if isinstance(ret, Tensor):
            if True:
                # The current implementation does not seem to need non-leaf BoundedTensor
                return ret
            else:
                # Enable this branch if non-leaf BoundedTensor should be kept
                ret = ret.as_subclass(cls)

        if isinstance(ret, tuple):
            ret = tuple(cls._convert(r) for r in ret)

        return ret

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        if not all(issubclass(cls, t) for t in types):
            return NotImplemented

        with _C.DisableTorchFunction():
            ret = func(*args, **kwargs)
            return cls._convert(ret)


class BoundedParameter(nn.Parameter):
    def __new__(cls, data, ptb, requires_grad=True):
        return BoundedTensor._make_subclass(cls, data, requires_grad)

    def __init__(self, data, ptb, requires_grad=True):
        self.ptb = ptb
        self.requires_grad = requires_grad

    def __deepcopy__(self, memo):
        if id(self) in memo:
            return memo[id(self)]
        else:
            result = type(self)(self.data.clone(), self.ptb, self.requires_grad)
            memo[id(self)] = result
            return result

    def __repr__(self):
        return 'BoundedParameter containing:\n{}\n{}'.format(
            self.data.__repr__(), self.ptb.__repr__())

    def __reduce_ex__(self, proto):
        raise NotImplementedError
