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
"""Affine maps z = W y + b between activation layers, evaluated with the graph's own nodes.

A `Segment` is the chain of nodes from the output y of one activation layer (or the network input)
to the preactivation z of the next: one Linear or Conv2d node, reshapes and constant
multiplications, and, in front of the first layer only, the input normalization and a zero
padding. `apply` (W^T g) uses the nodes' `bound_backward`, `forward` and `adjoint` (W y) use their
`forward`, and `AbsoluteMap` uses their `interval_propagate`.
"""

from math import prod
from types import SimpleNamespace

import torch
from torch import Tensor
import torch.nn.functional as F

from ..operators.add_sub import BoundAdd, BoundSub
from ..operators.base import Interval
from ..operators.bivariate import BoundMul
from ..operators.convolution import BoundConv, BoundPad
from ..operators.linear import BoundIdentity, BoundLinear
from ..operators.reshape import BoundFlatten, BoundReshape, BoundSqueeze, BoundUnsqueeze

RESHAPES = (BoundFlatten, BoundReshape, BoundSqueeze, BoundUnsqueeze, BoundIdentity)
POINTWISE = (BoundAdd, BoundSub, BoundMul)


class _Constant:
    """A stand-in for a constant input of a node, its values optionally transformed.

    `lower`, `upper` (default: the value) and `forward_value` pass through `transform`
    (a cast, zeros, one value per channel); everything else is read from the original node.
    """

    def __init__(self, node, transform=None):
        self._node = node
        for name in ('lower', 'upper', 'forward_value'):
            value = getattr(node, name, None)
            if value is None and name != 'forward_value':
                value = node.forward_value
            setattr(self, name,
                    transform(value) if transform is not None and isinstance(value, Tensor)
                    else value)

    def __getattr__(self, name):
        return getattr(self._node, name)


def _call(node, method, *args):
    """`node.<method>(*args)`, rebinding the node's existing attributes to their old values.

    `forward` records input shapes on BoundLinear, BoundAdd and BoundMul, and BoundPad its
    `padding`; the next bound pass reads them, so a map on other shapes must not change them.
    Attributes the method adds and in-place changes of attribute values are not undone.
    """
    state = dict(node.__dict__)
    try:
        return getattr(node, method)(*args)
    finally:
        node.__dict__.update(state)


def _cast(dtype, device):
    """A function that moves floating-point tensors to `dtype` and `device`; others stay."""
    def cast(value):
        if not value.is_floating_point():
            return value
        return value.to(dtype=dtype, device=device if device is not None else value.device)
    return cast


def _transform(node, j):
    """How `node` reads its constant input `j` (None: as it is).

    BoundPad reads its pads from the CPU and its zero fill as 0: converting a GPU tensor to a
    Python number would synchronize, which a captured CUDA graph does not allow.
    """
    if isinstance(node, BoundPad):
        return (lambda value: value.cpu()) if j == 1 else (lambda value: 0.0)
    return None


def _is_term(node, j):
    """Whether constant input `j` of `node` is added to its result (a bias, an addend)."""
    if isinstance(node, (BoundAdd, BoundSub)):
        return True
    return isinstance(node, (BoundLinear, BoundConv)) and j == 2


def _chain_input(node, previous):
    """The position of `previous` among the inputs of `node`."""
    positions = [i for i, item in enumerate(node.inputs) if item is previous]
    if len(positions) != 1:
        raise NotImplementedError(f'{node.name}: must read {previous.name} exactly once.')
    return positions[0]


def _constant_operand(node, position):
    """The constant operand of a pointwise node whose `position`-th input is the chain."""
    others = [item for i, item in enumerate(node.inputs) if i != position]
    if len(others) != 1 or others[0].perturbed:
        raise NotImplementedError(
            f'{node.name}: a pointwise node in an affine map must combine it with one constant.')
    return others[0]


class Segment:
    """The affine map `z = W y + b` in front of an activation layer.

    `nodes` runs from the node after `source` (the activation before, or the input node) to the
    preactivation; `positions[i]` is the input of node `i` that carries the chain and
    `inputs[i]` its inputs, with stand-ins (`_Constant`) for the constants. `layer` is
    the Linear or Conv2d node (`dense`: Linear); `input_shape` and `output_shape` exclude the
    batch. The maps take and return `[..., n]`; a coefficient reaches the nodes as
    `[rows, 1, *shape]`.
    """

    def __init__(self, nodes, source, inputs=None):
        self.nodes, self.source = tuple(nodes), source
        previous = [source] + list(self.nodes[:-1])
        self.positions = tuple(_chain_input(node, before)
                               for node, before in zip(self.nodes, previous))
        if inputs is None:
            inputs = tuple(tuple(item if j == position else _Constant(item, _transform(node, j))
                                 for j, item in enumerate(node.inputs))
                           for node, position in zip(self.nodes, self.positions))
        self.inputs = inputs
        self.input_shape = tuple(int(v) for v in source.output_shape[1:])
        self.output_shape = tuple(int(v) for v in self.nodes[-1].output_shape[1:])
        layers = [i for i, node in enumerate(self.nodes)
                  if isinstance(node, (BoundLinear, BoundConv))]
        if len(layers) != 1:
            raise NotImplementedError(
                f'{self.nodes[-1].name}: an affine map between activations needs exactly one '
                f'Linear or Conv2d node, found {len(layers)}.')
        self.index = layers[0]
        self.layer = self.nodes[self.index]
        self.dense = isinstance(self.layer, BoundLinear)
        self._check()
        self._bias = None
        self._linear_inputs = None

    @classmethod
    def between(cls, target, previous, root):
        """The segment from `previous` (an activation, or None for the input) to `target`.

        `target` is the preactivation node of an activation layer (or the final node, for the
        output head); the nodes are found by walking back through the inputs that depend on the
        input set.
        """
        stop = root if previous is None else previous
        nodes, node = [], target
        while node is not stop:
            if node is root or getattr(node, 'sdp_activation_kind', None) is not None:
                raise NotImplementedError(
                    f'{target.name}: the affine map does not start at {stop.name}.')
            perturbed = [item for item in node.inputs if item.perturbed]
            if len(perturbed) != 1:
                raise NotImplementedError(
                    f'{node.name}: an affine map between activations must have one '
                    f'input that depends on the input set, found {len(perturbed)}.')
            nodes.append(node)
            node = perturbed[0]
        return cls(reversed(nodes), stop)

    def _check(self):
        """The nodes are of the kinds of the module docstring, in that order."""
        first = not hasattr(self.source, 'sdp_activation_kind')
        for i, node in enumerate(self.nodes):
            if i == self.index or isinstance(node, RESHAPES):
                continue
            if isinstance(node, POINTWISE):
                _constant_operand(node, self.positions[i])
                if i > self.index and not isinstance(node, BoundMul):
                    raise NotImplementedError(
                        f'{node.name}: only a multiplication by a constant may follow the layer.')
                if i < self.index and not first:
                    raise NotImplementedError(
                        f'{node.name}: a pointwise map in front of a layer is supported for the '
                        'input normalization of the first layer only.')
                continue
            if isinstance(node, BoundPad) and i == self.index - 1 and first and not self.dense:
                value = node.inputs[2].forward_value if len(node.inputs) > 2 else 0.0
                if bool(torch.as_tensor(value).ne(0).any()):
                    raise NotImplementedError(
                        f'{node.name}: only a padding with zeros is supported.')
                continue
            raise NotImplementedError(
                f'{node.name}: {type(node).__name__} is not supported in an affine map between '
                'activations.')
        if not self.dense and self.layer.conv_dim != 2:
            raise NotImplementedError(f'{self.layer.name}: only Conv2d layers are supported.')

    def _transformed(self, transform, which=lambda node, j: True):
        """The inputs with the constants `which(node, j)` read through `transform`."""
        return tuple(
            tuple(item if j == position or not which(node, j) else _Constant(item, transform)
                  for j, item in enumerate(items))
            for node, items, position in zip(self.nodes, self.inputs, self.positions))

    def to(self, dtype=None, device=None):
        """The same map, its nodes reading their constants in `dtype` on `device`."""
        return Segment(self.nodes, self.source, self._transformed(_cast(dtype, device)))

    @property
    def dtype(self):
        """The dtype of the layer's weight, in which the nodes run."""
        return self.inputs[self.index][1].forward_value.dtype

    # ------------------------------------------------------------------
    # The map
    # ------------------------------------------------------------------
    def _backward(self, A):
        """Pass `A` at the output back through the nodes' `bound_backward` to `y`."""
        for node, inputs, position in zip(reversed(self.nodes), reversed(self.inputs),
                                          reversed(self.positions)):
            A = node.bound_backward(A, None, *inputs)[0][position][0]
        return A

    def apply(self, coefficient):
        r"""`W^T g`: `[..., n_z] -> [..., n_y]`, by the nodes' `bound_backward`."""
        leading = coefficient.shape[:-1]
        A = self._backward(coefficient.to(self.dtype).reshape(-1, 1, *self.output_shape))
        return A.reshape(*leading, -1).to(coefficient.dtype)

    def _walk(self, value, kind, stop=None):
        """Run `value` `[rows, *input_shape]` through `nodes[:stop]`.

        `kind` is as in `_node`. A reshaping node only reshapes (its `forward` would read
        the batch size of the graph).
        """
        rows = value.shape[0]
        for i, node in enumerate(self.nodes[:stop]):
            if isinstance(node, RESHAPES):
                value = value.reshape(rows, *node.output_shape[1:])
            else:
                value = self._node(i, value, kind)
        return value

    def _node(self, i, value, kind):
        """Node `i` on `value`, for `kind` 'affine', 'linear' or 'radius'.

        'affine' is the node's `forward`, 'linear' the same with its constant terms (bias, addend)
        zero, and 'radius' the radius of its `interval_propagate` of `[-value, value]`, which is
        `|A| value` for an affine node `A y + b`. The constant terms are left out there too, so
        the box stays centred at zero and the radius is exact.
        """
        node, position = self.nodes[i], self.positions[i]
        inputs = self.inputs[i]
        if kind != 'affine':
            if self._linear_inputs is None:
                self._linear_inputs = self._transformed(torch.zeros_like, _is_term)
            inputs = self._linear_inputs[i]
        if kind == 'radius':
            boxes = [Interval(-value, value) if j == position else Interval(item.lower, item.upper)
                     for j, item in enumerate(inputs)]
            image = _call(node, 'interval_propagate', *boxes)
            return (image.upper - image.lower) / 2
        return _call(node, 'forward', *[value if j == position else item.forward_value
                                        for j, item in enumerate(inputs)])

    def _map(self, value, kind):
        """`[..., n_y] -> [..., n_z]` (`_walk`)."""
        leading = value.shape[:-1]
        result = self._walk(value.to(self.dtype).reshape(-1, *self.input_shape), kind)
        return result.reshape(*leading, -1).to(value.dtype)

    def forward(self, value):
        r"""`W y + b`: `[..., n_y] -> [..., n_z]`, the preactivation of an input `y`."""
        return self._map(value, 'affine')

    def adjoint(self, value):
        r"""`W y`: `[..., n_y] -> [..., n_z]`, the map without its constants."""
        return self._map(value, 'linear')

    @property
    def bias(self):
        """`b` of `z = W y + b`, `[n_z]`: the preactivation of `y = 0`."""
        if self._bias is None:
            zero = self.inputs[self.index][1].forward_value.new_zeros(1, *self.input_shape)
            self._bias = self._walk(zero, 'affine').reshape(-1)
        return self._bias

    def bias_contribution(self, coefficient):
        """`g^T b`: `[..., n_z] -> [...]`."""
        return (coefficient * self.bias.to(coefficient)).sum(-1)

    def absolute(self):
        """The map of absolute values (`|W| |L|`, no constants), see `AbsoluteMap`."""
        return AbsoluteMap(self)

    # ------------------------------------------------------------------
    # The weights as numbers (the affine image, the Lipschitz ball, patches)
    # ------------------------------------------------------------------
    def _suffix_scale(self):
        """The product of the multiplications behind the layer, or None."""
        scale = None
        for i in range(self.index + 1, len(self.nodes)):
            node = self.nodes[i]
            if isinstance(node, BoundMul):
                constant = self.inputs[i][1 - self.positions[i]].forward_value
                scale = constant if scale is None else scale * constant
        return scale

    def weight(self):
        """`W` of a Linear layer, `[n_z, n_in]`, with the multiplications behind it folded in.

        `n_in` is the width of `y` (the nodes in front of a Linear layer only reshape or
        normalize pointwise).
        """
        if not self.dense:
            raise NotImplementedError(f'{self.layer.name} is not a Linear layer.')
        inputs = self.inputs[self.index]
        bias = inputs[2].forward_value if len(inputs) > 2 else None
        _, weight, _ = self.layer._preprocess(None, inputs[1].forward_value, bias)
        weight = weight.detach()
        scale = self._suffix_scale()
        if scale is not None:
            weight = weight * _per_output(scale, self.output_shape).reshape(-1).to(weight)[:, None]
        return weight

    def conv(self, padded=True):
        """The convolution of a Conv2d layer as numbers, a `SimpleNamespace`.

        `weight` `[c_out, c_in / groups, k_h, k_w]` and `bias` `[c_out]` (or None) have a
        multiplication behind the layer (one factor per channel) folded in; `input_shape` and
        `output_shape` are `(c, h, w)`; `stride`, `padding`, `dilation`, `groups` and
        `output_padding` are as for `conv2d` and `conv_transpose2d`. A zero padding in front
        is folded into `padding` and the kernel unless `padded` is False (on patches it is
        masked).
        """
        if self.dense:
            raise NotImplementedError(f'{self.layer.name} is not a convolution.')
        inputs = self.inputs[self.index]
        weight = inputs[1].forward_value.detach()
        bias = inputs[2].forward_value.detach() if self.layer.has_bias else None
        padding = tuple(self.layer.padding)
        if padded and self.index and isinstance(self.nodes[self.index - 1], BoundPad):
            weight, padding = _fold_zero_padding(
                self.nodes[self.index - 1], weight, padding, self.layer.dilation)
        scale = self._suffix_scale()
        if scale is not None:
            expanded = _per_output(scale, self.output_shape).reshape(self.output_shape[0], -1)
            channel = expanded[:, 0]
            if not torch.equal(expanded, channel[:, None].expand_as(expanded)):
                raise NotImplementedError(
                    f'{self.nodes[-1].name}: a multiplication behind a convolution must have one '
                    'factor per channel.')
            channel = channel.to(weight)
            weight = weight * channel.reshape(-1, 1, 1, 1)
            bias = None if bias is None else bias * channel
        stride, dilation = tuple(self.layer.stride), tuple(self.layer.dilation)
        input_shape, output_shape = self.input_shape, self.output_shape
        # conv_transpose2d gives (out - 1) stride - 2 padding + dilation (k - 1) + 1
        # + output_padding pixels; output_padding makes that the input size.
        output_padding = tuple(
            input_shape[1 + d] - (output_shape[1 + d] - 1) * stride[d] + 2 * padding[d] - 1
            - (weight.size(2 + d) - 1) * dilation[d] for d in range(2))
        return SimpleNamespace(
            weight=weight, bias=bias, input_shape=input_shape, output_shape=output_shape,
            stride=stride, padding=padding, dilation=dilation, groups=self.layer.groups,
            output_padding=output_padding)

    def root_nodes(self):
        """The pointwise nodes in front of the layer (the input normalization), in order."""
        return [(node, self.inputs[i], self.positions[i])
                for i, node in enumerate(self.nodes[:self.index]) if isinstance(node, POINTWISE)]

    def root_scale(self):
        """`|L|` of the input normalization `L x + t` in front of the layer, `[n_y]`, or None.

        The nodes in front of the layer (and of its padding) on ones, without their constant terms.
        """
        if not self.root_nodes():
            return None
        stop = self.index - 1 if isinstance(self.nodes[self.index - 1], BoundPad) else self.index
        ones = self.inputs[self.index][1].forward_value.new_ones(1, *self.input_shape)
        return self._walk(ones, 'linear', stop).abs().reshape(-1)


def _per_output(constant, shape):
    """A constant written out for one sample, `shape`.

    A leading batch axis must be of length 1.
    """
    if constant.ndim > len(shape):
        constant = constant.reshape(-1, *constant.shape[-len(shape):])
        if constant.shape[0] != 1:
            raise NotImplementedError(
                'A constant of an affine map must be the same for every sample.')
        constant = constant[0]
    return torch.broadcast_to(constant, shape)


class AbsoluteMap:
    """The map of absolute values `|W| |L|` of a segment, without its constants.

    `adjoint(v) = |W| v` is the radius of the nodes' `interval_propagate` of `[-v, v]` and
    `apply(g) = |W|^T g` its transpose, by a vector-Jacobian product. They give the row and
    column sums of `|K|` for the split-PDHG step sizes.
    """

    def __init__(self, segment):
        self.segment = segment

    def adjoint(self, value):
        return self.segment._map(value, 'radius')

    def apply(self, coefficient):
        segment = self.segment
        leading = coefficient.shape[:-1]
        rows = coefficient.reshape(-1, coefficient.shape[-1])
        with torch.enable_grad():
            point = rows.new_zeros(rows.shape[0], prod(segment.input_shape), requires_grad=True)
            image = segment._map(point, 'radius')
            result, = torch.autograd.grad(image, point, rows)
        return result.reshape(*leading, -1)


def _fold_zero_padding(pad, weight, padding, dilation):
    """A zero padding in front of a convolution folded into it: the kernel and `(P_h, P_w)`.

    `pad` (a BoundPad) adds `(left, right, top, bottom)` zeros; `weight`
    `[c_out, c_in, k_h, k_w]` and the symmetric `padding` `(p_h, p_w)` are those of the
    convolution. With the input padded by `a` before and `b` after in a dimension, the
    symmetric padding `P = max(a, b)` and a kernel extended by `P - a` zeros before and
    `P - b` after give exactly the same outputs.
    """
    if tuple(dilation) != (1, 1):
        raise NotImplementedError('A padding is folded only into a convolution without dilation.')
    left, right, top, bottom = (int(v) for v in pad.padding)
    before = (top + padding[0], left + padding[1])
    after = (bottom + padding[0], right + padding[1])
    symmetric = tuple(max(a, b) for a, b in zip(before, after))
    weight = F.pad(weight, (symmetric[1] - before[1], symmetric[1] - after[1],
                            symmetric[0] - before[0], symmetric[0] - after[0]))
    return weight, symmetric


def segments(net):
    """The segment in front of every activation layer of `net`, from the input."""
    root = net[net.root_names[0]]
    result, previous = [], None
    for node in net.get_enabled_alpha_activations():
        if len(node.inputs) != 1:
            raise NotImplementedError(f'{node.name}: an activation must have one input.')
        result.append(Segment.between(node.inputs[0], previous, root))
        previous = node
    return result


def output_head(net, final_name, C, last_activation):
    """The objective `C out` as a coefficient on the last activation and a constant.

    `out = W y + b` with `y` the output of `last_activation`, and `C` is
    `[batch, spec, n_out]`. Returns `C W` `[spec, batch, n]` and `C b` `[spec, batch]`.
    """
    head = Segment.between(net[final_name], net[last_activation], net[net.root_names[0]])
    C = C.transpose(0, 1)
    return head.apply(C), head.bias_contribution(C)


# ----------------------------------------------------------------------
# Patches mode
# ----------------------------------------------------------------------
def _existing(value, mask):
    """`value` `[..., elements, n]` with the entries of neurons that do not exist set to zero.

    The leading axes of `value` may be flattened. `mask` is `[elements, n]`, zeros and
    ones; None leaves `value` as it is.
    """
    if mask is None:
        return value
    elements, n = mask.shape
    return (value.reshape(-1, elements, n) * mask.to(value)).reshape(value.shape)


def _masked(value, mask):
    """`_existing` for `value` `[rows, c, h, w]` (the layout inside the nodes)."""
    return value if mask is None else _existing(value.reshape(value.shape[0], -1), mask).reshape(
        value.shape)


def _per_channel(constant, shape):
    """A constant of a node with output `shape` `(c, h, w)`, one value per channel.

    Returns `[c, 1, 1]`.
    """
    return _per_output(constant, shape)[:, :1, :1]


def per_channel(segment):
    """`segment` with the constants of its pointwise nodes as one value per channel.

    A patch has not the pixels of the layer, so these constants are taken at one pixel of each
    channel (problem.plan_patches checks that they agree); BoundMul then multiplies `Patches`
    channel by channel.
    """
    inputs = tuple(
        tuple(item if j == position or not isinstance(node, POINTWISE) else _Constant(
            item, lambda value, shape=tuple(node.output_shape[1:]): _per_channel(value, shape))
              for j, item in enumerate(items))
        for node, items, position in zip(segment.nodes, segment.inputs, segment.positions))
    return Segment(segment.nodes, segment.source, inputs)


class PatchSegment(Segment):
    """A Conv2d layer between the receptive fields (patches) of the neurons of a later layer.

    A batch element is one pixel of the bounded layer for one input set (`q * batch + b`) and
    holds the patch of that pixel in every layer (problem.py). Padding positions of the network
    are not neurons; `input_mask` `[elements, n_in]` and `output_mask` `[elements, n_out]`
    (None: all are neurons) leave them out, with `p(y) = L y + t` the input normalization:

        apply(g)     L M_in W^T (M_out g)         by `bound_backward` on `Patches`
        forward(y)   M_out (W (M_in p(y)) + b)    by `forward`, skipping padding nodes

    The convolution in `forward` is unpadded (a patch is its receptive field). `input_shape`
    and `output_shape` are `(c, h, w)` of the patches, `output_patches` their geometry at
    the output and `batch` the number of input sets.
    """

    def __init__(self, segment, input_shape, output_shape, batch, output_patches,
                 input_mask=None, output_mask=None, inputs=None):
        if inputs is None:
            inputs = per_channel(segment).inputs
        super().__init__(segment.nodes, segment.source, inputs)
        self.segment = segment
        self.input_shape, self.output_shape = tuple(input_shape), tuple(output_shape)
        self.batch, self.output_patches = batch, output_patches
        self.input_mask, self.output_mask = input_mask, output_mask
        self._conv = None

    def conv(self):
        """The convolution as numbers, as `Segment.conv`, on the patches (no padding)."""
        if self._conv is None:
            conv = self.segment.conv(padded=False)
            self._conv = SimpleNamespace(
                weight=conv.weight, bias=conv.bias, input_shape=self.input_shape,
                output_shape=self.output_shape, stride=conv.stride, padding=(0, 0),
                dilation=conv.dilation, groups=conv.groups, output_padding=(0, 0))
        return self._conv

    def _node(self, i, value, kind):
        node = self.nodes[i]
        if isinstance(node, BoundPad):
            return value
        if isinstance(node, BoundConv):
            value = _masked(value, self.input_mask)
            inputs = self.inputs[i]
            weight = inputs[1].forward_value
            bias = inputs[2].forward_value if kind == 'affine' and node.has_bias else None
            if kind == 'radius':
                weight = weight.abs()
            return node.F_conv(value, weight, bias, node.stride, 0, node.dilation, node.groups)
        return super()._node(i, value, kind)

    def _walk(self, value, kind, stop=None):
        value = super()._walk(value, kind, stop)
        return value if stop is not None else _masked(value, self.output_mask)

    def apply(self, coefficient):
        """`L M_in W^T (M_out g)`: `[..., n_out] -> [..., n_in]`, by `bound_backward`."""
        leading = coefficient.shape[:-1]
        rows = _existing(coefficient, self.output_mask).to(self.dtype)
        # The rows are objectives, not neurons of the start layer, so no unstable_idx;
        # the padding is masked here, so BoundConv does not mask it again.
        patches = self.output_patches.create_similar(
            rows.reshape(-1, self.batch, *self.output_shape), padding_pos_masked=True)
        result = self._backward(patches).patches.reshape(*leading, -1)
        return _existing(result, self.input_mask).to(coefficient.dtype)

    def bias_contribution(self, coefficient):
        """`g^T forward(0)`: `[..., n_out] -> [...]`; `forward(0)` differs between patches."""
        masks = [mask for mask in (self.output_mask, self.input_mask) if mask is not None]
        elements = masks[0].shape[0] if masks else 1
        zero = coefficient.new_zeros(elements, prod(self.input_shape))
        bias = self.forward(zero)
        return (coefficient.reshape(-1, elements, bias.shape[-1]) * bias).sum(-1).reshape(
            coefficient.shape[:-1])

    def to(self, dtype=None, device=None):
        """The same map in `dtype` on `device` (see `Segment.to`)."""
        cast = _cast(dtype, device)
        return PatchSegment(
            self.segment.to(dtype, device), self.input_shape, self.output_shape, self.batch,
            self.output_patches,
            None if self.input_mask is None else cast(self.input_mask),
            None if self.output_mask is None else cast(self.output_mask),
            inputs=self._transformed(cast))
