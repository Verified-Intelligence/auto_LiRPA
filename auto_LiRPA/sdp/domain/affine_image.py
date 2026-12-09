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
"""Input sets for the affine image of each layer.

A layer sees z = W x + b with x - xhat in a set E: the input ball or box for the first layer, and
for later layers either a naive ball (ellipsoid kind 'lipschitz') or the ellipsoid of the previous
layer mapped through its activation (kind 'generator').
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F

from .input_set import root_domain


def _conv_output_padding(output_shape, input_shape, weight, stride, dilation, padding):
    """Return the `output_padding` of `conv_transpose2d` that gives back `input_shape`.

    Both shapes are `[1, C, H, W]`.
    """
    return tuple(
        int(input_shape[2 + i]) - (int(output_shape[2 + i]) - 1) * stride[i]
        + 2 * padding[i] - 1 - (int(weight.size(2 + i)) - 1) * dilation[i]
        for i in range(2))


def _conv_spectral_norm(weight, input_shape, output_shape, stride, padding, dilation,
                        groups, iterations=5000):
    """Return the largest singular value of a convolution `K`, by power iteration.

    `weight` is `[out_c, in_c / groups, kh, kw]`; both shapes are `[1, C, H, W]`.
    """
    with torch.no_grad():
        output_padding = _conv_output_padding(
            output_shape, input_shape, weight, stride, dilation, padding)
        x = torch.randn(input_shape, device=weight.device, dtype=weight.dtype)
        x = x / x.view(x.size(0), -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1)
        for _ in range(iterations):
            y = F.conv2d(x, weight, bias=None, stride=stride, padding=padding,
                         dilation=dilation, groups=groups)
            conv_norm = y.reshape(y.size(0), -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1)
            x = F.conv_transpose2d(y / conv_norm, weight, bias=None, stride=stride,
                                   padding=padding, dilation=dilation, groups=groups,
                                   output_padding=output_padding)
            x = x / x.reshape(x.size(0), -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1)
        return conv_norm.view(conv_norm.size(0), -1).max(dim=1)[0]


def spectral_norm(link):
    """Return the spectral norm of the plain weight of a link.

    An SVD for a Linear layer, power iteration (cached per kernel) for a convolution.
    """
    if link.dense:
        weight = link.weight()
        _, singular_values, _ = torch.svd(weight.double())
        return singular_values[0].to(weight).reshape(())
    conv = link.conv()
    weight = conv.weight.double()
    sigma = _cached_conv_spectral_norm(
        weight.cpu().numpy().tobytes(), tuple(weight.shape), str(weight.device),
        (1, *conv.input_shape), (1, *conv.output_shape), tuple(conv.stride),
        tuple(conv.padding), tuple(conv.dilation), conv.groups, 5000)
    return sigma.to(conv.weight).reshape(())


@lru_cache(maxsize=64)
def _cached_conv_spectral_norm(data, shape, device, input_shape, output_shape, stride, padding,
                               dilation, groups, iterations):
    """Call `_conv_spectral_norm` once per kernel, since its power iteration is expensive."""
    weight = torch.frombuffer(bytearray(data), dtype=torch.float64).reshape(shape).to(device)
    return _conv_spectral_norm(weight, input_shape, output_shape, stride, padding, dilation,
                               groups, iterations=iterations)


def naive_radii(links, lipschitz, eps):
    """Return the radii `(rho_x, rho_z)` of the naive ball propagation of SDP-CROWN.

        rho_x[0] = eps,   rho_z[k] = s_k ||W_k||_2 rho_x[k],   rho_x[k+1] = L_k rho_z[k],

    with `s_0` the largest `|L|` of the input normalization (1 otherwise).

    Args:
        links: The affine maps in front of the activation layers.
        lipschitz: `L_k`, the Lipschitz constant of each activation.
        eps: Radius of the input ball, `[batch]` or a scalar.

    Returns:
        Two lists with one radius `[batch]` per layer.
    """
    rho_x, rho_z = [], []
    radius = eps
    for k, (link, slope) in enumerate(zip(links, lipschitz)):
        rho_x.append(radius)
        scale = link.root_scale() if k == 0 else None
        factor = spectral_norm(link) * (1.0 if scale is None else scale.amax())
        rho_z.append(radius * factor)
        radius = rho_z[-1] * slope
    return rho_x, rho_z


def activation_ellipsoid(node, center, d, lower, upper):
    """Return an ellipsoid `E(xhat, a)` around `sigma(center)` with every reachable output.

    Coordinate `i` moves by at most `L_i |z_i - c_i|`, with `L_i` the largest secant slope
    from `c_i`, so `a_i = L_i d_i`, enlarged to cover the float32 rounding of `xhat`.

    Args:
        node: The activation node.
        center: Centre `c` of the input ellipsoid, `[batch, n]`.
        d: Semi-axes of the input ellipsoid, `[batch, n]`.
        lower: Lower bound of the reachable `z`, `[batch, n]`.
        upper: Upper bound of the reachable `z`, `[batch, n]`.

    Returns:
        Float32 `(xhat, a)`, `[batch, n]` each.
    """
    from ..constraints.sectors import harden_sector_numbers
    c = center.double()
    high = torch.maximum(upper.double(), c)
    if node.sdp_activation_kind == 'relu':
        lip = torch.where(high <= 0, torch.zeros_like(c),
                          torch.where(c < 0, high / (high - c), torch.ones_like(c)))
        lip = torch.where(lip > 0, torch.nextafter(lip, torch.full_like(lip, math.inf)), lip)
    else:
        # The interval in float32 contains the float32 centre exactly.
        low32, high32 = node._sdp_interval(torch.minimum(lower, center),
                                           torch.maximum(upper, center))
        anchors = center.unsqueeze(-1)
        slope_low, slope_high = node.sdp_activation_sector_bounds(
            low32.unsqueeze(-1), high32.unsqueeze(-1), anchors)
        slope_low, slope_high = harden_sector_numbers(node, anchors, slope_low, slope_high)
        lip = torch.maximum(slope_low.abs(), slope_high.abs()).squeeze(-1).double()
    value = node.sdp_activation_func(c)
    xhat = value.float()
    delta = (value - xhat.double()).abs()
    if node.sdp_activation_kind != 'relu':
        delta = delta + 8 * torch.finfo(torch.float64).eps * (1 + value.abs())
    # (|e| + delta)^2 <= (1 + t) e^2 + (1 + 1/t) delta^2, summed: (1 - s) + s = 1.
    t = s = 1e-3
    count = delta.gt(0).sum(-1, keepdim=True).clamp_min(1)
    square = ((1 + t) * (lip * d.double()).square() / (1 - s)
              + (1 + 1 / t) * count * delta.square() / s)
    # The float64 arithmetic above: a relative 1e-12 covers it many times.
    exact = torch.nextafter((square * (1 + 1e-12)).sqrt(), torch.full_like(square, math.inf))
    a = exact.float()
    a = torch.where(a.double() < exact, torch.nextafter(a, torch.full_like(a, math.inf)), a)
    return xhat, torch.where(square > 0, a, torch.zeros_like(a))


def input_set(net, activations, links, k, rho_x):
    """Return the centre `[batch, n_in]`, semi-axes and reduction of the input set of link `k`.

    Link 0 has the input set of the network; a later link the naive ball around the nominal
    output of the activation before (radius `rho_x[k]` of `naive_radii`). The reduction is
    'max' for a ball and 'sum' for a box.
    """
    root = net[net.root_names[0]]
    link = links[k]
    if k == 0:
        center, radius, norm = root_domain(root.perturbation, root.value, dtype=torch.float32)
        center = center.flatten(1)
        if norm == 2:
            d = torch.as_tensor(radius, dtype=center.dtype, device=center.device)
            d = d.reshape(-1, 1).expand(center.shape[0], center.shape[1])
            reduction = 'max'
        else:
            d, reduction = radius, 'sum'
        scale = link.root_scale()
        if scale is not None:
            d = d * scale
        return center, d.contiguous(), reduction
    # The nominal output of the activation before, and the naive radius.
    center = net.get_forward_value(activations[k - 1]).flatten(1).to(torch.float32)
    radius = torch.as_tensor(rho_x[k], dtype=center.dtype, device=center.device)
    d = radius.reshape(-1, 1).expand_as(center).contiguous()
    return center, d, 'max'
