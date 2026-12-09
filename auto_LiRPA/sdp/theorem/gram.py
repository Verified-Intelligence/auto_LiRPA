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
"""Matrix M = diag(d) W^T diag(r) W diag(d) of the affine-image form, and its row bounds.

The row bounds gamma_i(M) = max(0, M_ii + sum_{j != i} |M_ij| l_j / l_i) are computed for a Linear
or Conv2d W without forming M. In a convolution two inputs interact only if one kernel patch covers
both, so each kernel offset is one transposed convolution of r (`ConvGram`). The norm ||gamma(M)||
is differentiable in r and l; with q = inf only the largest row counts (`gamma_norm`).
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor

from ...patches import inplace_unfold


class DenseGram:
    """`W` of a Linear layer, `[n, n_in]`."""

    def __init__(self, W, row_chunk=128):
        self.W, self.row_chunk = W, row_chunk
        self.n, self.n_in = W.shape

    def cast(self, cast):
        """Return the same map with `cast` applied to `W` (`self` if nothing changes)."""
        W = cast(self.W)
        return self if W is self.W else DenseGram(W, self.row_chunk)

    def row_norms(self, d):
        """Return the norms `|d W_i|` of the rows of `W diag(d)`, `[..., n]`."""
        return (self.W.square() @ d.square().unsqueeze(-1)).squeeze(-1).sqrt()

    def gamma(self, r, d, l=None):
        """Return `(gamma(M), |M| l)`, both `[rows, n_in]`.

        `r` is `[rows, n]`, `d` `[m, n_in]` repeating over the rows and `l`
        `[rows, n_in]`.
        """
        d = _tile(d, r.shape[0])
        v = d if l is None else d * l
        gammas, products = [], []
        for start in range(0, self.n_in, self.row_chunk):
            end = min(start + self.row_chunk, self.n_in)
            block = (self.W[:, start:end].T.unsqueeze(0) * r.unsqueeze(1)) @ self.W
            d_block = d[:, start:end]
            sums = (block.abs() * v.unsqueeze(1)).sum(-1)
            local = torch.arange(end - start, device=block.device)
            diagonal = block[:, local, local + start] * d_block.square()
            product = d_block * sums
            scaled = product if l is None else product / l[:, start:end]
            gammas.append((scaled - diagonal.abs() + diagonal).clamp_min(0))
            products.append(product)
        return torch.cat(gammas, -1), torch.cat(products, -1)


def _tile(d, rows):
    """Repeat `d` `[m, n_in]` to `rows` rows, `m` dividing `rows`.

    The input set of a row does not depend on the objective, and the rows are objective-major.
    """
    return d if d.shape[0] == rows else d.repeat(rows // d.shape[0], 1)


class _OffsetKernel(NamedTuple):
    """The products of the kernel at one offset of a pair of inputs (one transposed conv)."""
    kernel: Tensor   # K[o, c, a, b] K[o, c', a + dh, b + dw], [c_out, c_in^2, a range, b range]
    dh: int
    dw: int
    top: int         # the smallest a
    left: int        # the smallest b


def _offset_kernels(K):
    """Return one `_OffsetKernel` per pair of inputs up to symmetry.

    The offsets are `(dh, dw)` with `dh > 0`, or `dh = 0` and `dw >= 0`.
    """
    c_out, c_in, kh, kw = K.shape
    kernels = []
    for dh in range(kh):
        for dw in range(-(kw - 1), kw):
            if dh == 0 and dw < 0:
                continue
            left = max(0, -dw)
            first = K[:, :, :kh - dh, left:kw - max(0, dw)]
            second = K[:, :, dh:, left + dw:left + dw + first.shape[-1]]
            kernel = (first[:, :, None] * second[:, None]).reshape(
                c_out, c_in * c_in, *first.shape[-2:])
            if bool(kernel.any()):
                kernels.append(_OffsetKernel(kernel, dh, dw, 0, left))
    return kernels


def _all_offsets_kernel(K):
    """Return `K[o, c, a, b] K[o, c', a + dh, b + dw]` for every `(c, c', dh, dw)`.

    Zero where `a + dh` or `b + dw` is off the kernel; the shape is
    `[c_out, c_in^2 (2 k_h - 1) (2 k_w - 1), k_h, k_w]`.
    """
    c_out, c_in, kh, kw = K.shape
    oh, ow = 2 * kh - 1, 2 * kw - 1
    kernel = K.new_zeros(c_out, c_in, c_in, oh, ow, kh, kw)
    for dh in range(-(kh - 1), kh):
        for dw in range(-(kw - 1), kw):
            top, left = max(0, -dh), max(0, -dw)
            first = K[:, :, top:kh - max(0, dh), left:kw - max(0, dw)]
            second = K[:, :, top + dh:top + dh + first.shape[-2],
                       left + dw:left + dw + first.shape[-1]]
            kernel[:, :, :, dh + kh - 1, dw + kw - 1,
                   top:top + first.shape[-2], left:left + first.shape[-1]] = (
                first[:, :, None] * second[:, None])
    return kernel.reshape(c_out, c_in * c_in * oh * ow, kh, kw)


class ConvGram:
    """`W` of a Conv2d layer: `K` `[c_out, c_in, k_h, k_w]` and its geometry.

    For the input `(c, y, x)` and the output `(o, p, t)`,
    `W = K[o, c, y - s p + pad, x - s t + pad]`, so the entry of `G = W^T diag(r) W` for
    `(c, y, x)` and `(c', y + dh, x + dw)` is

        sum_{o, a, b} r[o, (y + pad - a) / s, (x + pad - b) / s]
                      K[o, c, a, b] K[o, c', a + dh, b + dw],

    a transposed convolution of `r` with the products of the kernel. Few input channels (the
    first layers, many small problems): one call with every offset (`gram_patches` gives
    `G` in the layout of the library's `Patches` over the input image). Many channels: one
    call per offset, half of them by symmetry, with only the kernel entries that overlap.

    The kernel products are computed once per object; `K` must not be modified in place
    (`cast` makes a new object for a new `K`).
    """

    # Up to this many input channels all offsets go in one transposed convolution.
    one_call_channels = 4

    def __init__(self, K, stride, padding, output_padding, input_shape, output_shape):
        self.K, self.stride, self.padding = K, tuple(stride), tuple(padding)
        self.output_padding = tuple(output_padding)
        self.input_shape, self.output_shape = tuple(input_shape), tuple(output_shape)
        self.n_in = self.input_shape[0] * self.input_shape[1] * self.input_shape[2]
        self.n = self.output_shape[0] * self.output_shape[1] * self.output_shape[2]
        # {(builder, absolute): kernel products of K or |K|}, see `_kernel`.
        self._kernels = {}

    @classmethod
    def of(cls, link):
        """Return the map of the convolution of `link` (graph.Segment)."""
        conv = link.conv()
        if conv.groups != 1 or tuple(conv.dilation) != (1, 1):
            raise NotImplementedError(
                'The affine image needs convolutions without groups or dilation.')
        return cls(conv.weight, conv.stride, conv.padding, conv.output_padding,
                   conv.input_shape, conv.output_shape)

    def cast(self, cast):
        """Return the same map with `cast` applied to `K` (`self` if nothing changes)."""
        K = cast(self.K)
        if K is self.K:
            return self
        return ConvGram(K, self.stride, self.padding, self.output_padding, self.input_shape,
                        self.output_shape)

    def forward(self, x):
        """Return `W x` for `x` `[..., n_in]`, as `[rows, n]`."""
        x = x.reshape(-1, *self.input_shape).to(self.K)
        return F.conv2d(x, self.K, stride=self.stride, padding=self.padding).flatten(1)

    def _kernel(self, builder, absolute=False):
        """Return `builder(K)` (`builder(|K|)` if `absolute`), computed once."""
        key = (builder, absolute)
        if key not in self._kernels:
            self._kernels[key] = builder(self.K.abs() if absolute else self.K)
        return self._kernels[key]

    def row_norms(self, d):
        """Return the norms `|d W_i|` of the rows of `W diag(d)`, `[..., n]`."""
        leading = d.shape[:-1]
        d2 = d.reshape(-1, *self.input_shape).to(self.K).square()
        squares = F.conv2d(d2, self.K.square(), stride=self.stride, padding=self.padding)
        return squares.clamp_min(0).sqrt().reshape(*leading, -1)

    def gamma(self, r, d, l=None):
        """Return `(gamma(M), |M| l)`, both `[rows, n_in]`, for all rows in one call.

        `r` is `[rows, n]`, `d` `[m, n_in]` repeating over the rows and `l`
        `[rows, n_in]`.
        """
        d = d.to(self.K)
        if self.input_shape[0] <= self.one_call_channels:
            return self._gamma_one_call(r, d if l is None else _tile(d, r.shape[0]), l)
        return self._gamma_per_offset(r, _tile(d, r.shape[0]), l)

    @property
    def patch_size(self):
        """Return `(2 k_h - 1, 2 k_w - 1)`: the inputs a kernel patch can pair with an input."""
        _, _, kh, kw = self.K.shape
        return 2 * kh - 1, 2 * kw - 1

    def _gram(self, r, absolute=False):
        """Return `G = W^T diag(r) W` as one transposed convolution, in its own layout.

        The layout is `[rows, c_in, c_in p_h p_w, h, w]` (channel `(c, c', a, b)`, see
        `gram_patches`). `absolute`: use `|W|`.
        """
        rows = r.shape[0]
        c_in, height, width = self.input_shape
        G = F.conv_transpose2d(r.reshape(rows, *self.output_shape).to(self.K),
                               self._kernel(_all_offsets_kernel, absolute),
                               stride=self.stride, padding=self.padding,
                               output_padding=self.output_padding)
        return G.reshape(rows, c_in, -1, height, width)

    def gram_patches(self, r, absolute=False):
        """Return `G = W^T diag(r) W` in the layout of the library's `Patches`, rows first.

        The result is `[rows, c_in, h, w, c_in, p_h, p_w]` for `r` `[rows, n]`: entry
        `[c, y, x, c', a, b]` is `G` of the inputs `(c, y, x)` and
        `(c', y + a - k_h + 1, x + b - k_w + 1)` (`p` the `patch_size`). Entries whose
        second input is off the image are not zero here; `input_patches` of the input set
        leaves them out. `absolute`: use `|W|`.
        """
        c_in, height, width = self.input_shape
        ph, pw = self.patch_size
        G = self._gram(r, absolute)
        return G.reshape(-1, c_in, c_in, ph, pw, height, width).permute(0, 1, 5, 6, 2, 3, 4)

    def gram_patches_transpose(self, Y, absolute=False):
        """Return the transpose of `gram_patches`, `diag(W Y W^T)` `[rows, n]`.

        `Y` is `[rows, c_in, h, w, c_in, p_h, p_w]`.
        """
        rows = Y.shape[0]
        c_in, height, width = self.input_shape
        ph, pw = self.patch_size
        Y = Y.reshape(rows, c_in, height, width, c_in, ph, pw).permute(0, 1, 4, 5, 6, 2, 3)
        Y = Y.reshape(rows, -1, height, width).to(self.K)
        return F.conv2d(Y, self._kernel(_all_offsets_kernel, absolute), stride=self.stride,
                        padding=self.padding).flatten(1)

    def input_patches(self, v):
        """Return the patches of `v` `[m, n_in]` around every input.

        The result is `[m, h, w, c_in, p_h, p_w]`, from the library's `inplace_unfold`, in the
        layout of the last axes of `gram_patches`, and zero off the image.
        """
        _, _, kh, kw = self.K.shape
        return inplace_unfold(v.reshape(-1, *self.input_shape), self.patch_size,
                              padding=(kh - 1, kw - 1))

    def _gamma_one_call(self, r, d, l):
        """Return `gamma` from one transposed convolution with every kernel offset."""
        rows = r.shape[0]
        m = d.shape[0]
        c_in, height, width = self.input_shape
        ph, pw = self.patch_size
        G = self._gram(r)
        # The patches of d l around every input, in the layout of G; without l the objectives of
        # a pixel share them. Summing |G| times them in this layout is the product of the
        # library's Patches.matmul without its copy of G into a batched-matmul layout (the hot
        # step of Adam).
        v = d if l is None else d * l.to(self.K)
        patches = self.input_patches(v).permute(0, 3, 4, 5, 1, 2).reshape(m, 1, -1, height, width)
        total = (G.reshape(-1, m, c_in, c_in * ph * pw, height, width).abs() * patches).sum(3)
        channels = torch.arange(c_in, device=G.device)
        diagonal = G[:, channels, channels * ph * pw + (ph // 2) * pw + pw // 2].reshape(
            -1, m, c_in, height, width)
        d = d.reshape(1, m, c_in, height, width)
        product = d * total
        scaled = (product if l is None
                  else product / l.reshape(1, m, c_in, height, width).to(self.K))
        diagonal = diagonal * d.square()
        gamma = (scaled - diagonal.abs() + diagonal).clamp_min(0)
        return gamma.reshape(rows, -1), product.reshape(rows, -1)

    def _gamma_per_offset(self, r, d, l):
        """Return `gamma` from one transposed convolution per kernel offset."""
        rows = r.shape[0]
        c_in, height, width = self.input_shape
        r = r.reshape(rows, *self.output_shape).to(self.K)
        d = d.reshape(rows, c_in, height, width).to(self.K)
        v = d if l is None else d * l.reshape(rows, c_in, height, width).to(self.K)
        pad_h, pad_w = self.padding
        total = torch.zeros_like(d)
        diagonal = None
        for offset in self._kernel(_offset_kernels):
            block = F.conv_transpose2d(r, offset.kernel, stride=self.stride)
            # Index i of the block is the input y = i + top - pad; both inputs must exist.
            y0, x0 = offset.top - pad_h, offset.left - pad_w
            y_lo, y_hi = max(0, y0), min(height - offset.dh, block.shape[-2] + y0)
            x_lo = max(0, -offset.dw, x0)
            x_hi = min(width, width - offset.dw, block.shape[-1] + x0)
            if y_hi <= y_lo or x_hi <= x_lo:
                continue
            block = block[..., y_lo - y0:y_hi - y0, x_lo - x0:x_hi - x0].reshape(
                rows, c_in, c_in, y_hi - y_lo, x_hi - x_lo)
            magnitude = block.abs()
            here = (y_lo, y_hi, x_lo, x_hi)
            there = (y_lo + offset.dh, y_hi + offset.dh, x_lo + offset.dw, x_hi + offset.dw)
            total = total + _placed(
                torch.einsum('rcehw,rehw->rchw', magnitude, _cut(v, there)), here, total)
            if offset.dh or offset.dw:
                total = total + _placed(
                    torch.einsum('rcehw,rchw->rehw', magnitude, _cut(v, here)), there, total)
            else:
                diagonal = _placed(block.diagonal(dim1=1, dim2=2).permute(0, 3, 1, 2), here, total)
        product = d * total
        scaled = product if l is None else product / l.reshape(-1, c_in, height, width).to(self.K)
        if diagonal is None:
            diagonal = torch.zeros_like(d)
        diagonal = diagonal * d.square()
        gamma = (scaled - diagonal.abs() + diagonal).clamp_min(0)
        return gamma.flatten(1), product.flatten(1)


def _cut(tensor, region):
    """Return `region` `(top, bottom, left, right)` of the last two axes of `tensor`."""
    return tensor[..., region[0]:region[1], region[2]:region[3]]


def _placed(values, region, like):
    """Place `values` at `region` of an image of the size of `like`, zero elsewhere."""
    return F.pad(values, (region[2], like.shape[-1] - region[3],
                          region[0], like.shape[-2] - region[1]))


class AffineImage(NamedTuple):
    """The preactivations `z = W x + b` of a layer as the affine image of `E_p(xhat, d)`.

    `gram` is the `DenseGram` or `ConvGram` of `W`, `d` the semi-axes
    `[..., n_in]` (a ball: all `rho`), `input_norm` the `p` of the input set (2 or inf:
    the norm of `gamma(M)` is then the largest row or the sum of the rows),
    `perron_iterations` the power steps that choose the scale `l` of `M` on `p = 2`, and
    `learn_scale` whether Adam optimizes `log l` instead.
    """
    gram: object
    d: Tensor
    input_norm: float = 2
    perron_iterations: int = 0
    learn_scale: bool = False


def perron_step(l, product):
    """Return the next scale `l` from `|M| l`, `[rows, n_in]`.

    Every `l > 0` gives a valid bound. The geometric mean with the old `l` keeps the steps
    from cycling on a periodic `|M|`.
    """
    top = product.amax(-1, keepdim=True).clamp_min(torch.finfo(product.dtype).tiny)
    return (l * (product / top).clamp_min(1e-6)).sqrt()


def gamma_norm(image, r, l=None, smoothing=0.0):
    """Return `||gamma(M)||_q` `[rows]` for `r` `[rows, n]`, differentiable in `r`, `l`.

    On `p = 2` the value is the largest row; with `smoothing > 0` its gradient is that of
    `T log sum_j exp(gamma_j / T)`, `T` = `smoothing` times the largest row, so that a step
    sees every row near the top.
    """
    d = image.d.reshape(-1, image.gram.n_in)
    if image.input_norm != 2:
        return image.gram.gamma(r, d, l)[0].sum(-1)
    moving = r.requires_grad or (l is not None and l.requires_grad)
    if smoothing > 0 and torch.is_grad_enabled() and moving:
        gamma, _ = image.gram.gamma(r, d, l)
        largest = gamma.detach().amax(-1)
        T = (smoothing * largest).clamp_min(torch.finfo(gamma.dtype).tiny)
        smooth = T * torch.logsumexp(gamma / T[:, None], -1)
        return largest + smooth - smooth.detach()
    return image.gram.gamma(r, d, l)[0].amax(-1)


def image_term(r, image, log_l=None):
    """Return the affine-image term `||gamma(M)||_q` `[...]`; every scale `l > 0` is valid.

    Args:
        r: Diagonal of `M`'s middle factor, `[..., n]`.
        image: The `AffineImage` of the layer.
        log_l: `log l` `[..., n_in]`. If None, `l = 1`, or on `p = 2` with
            `perron_iterations` the best of that many power steps of `l` from `l = 1`.
    """
    leading = r.shape[:-1]
    rows = r.reshape(-1, r.shape[-1])
    d = image.d.reshape(-1, image.d.shape[-1])
    if rows.shape[0] % d.shape[0]:
        d = image.d.expand(*leading, image.d.shape[-1]).reshape(-1, image.d.shape[-1])
    image = image._replace(d=d)
    if log_l is not None:
        if log_l.shape != (*leading, image.gram.n_in):
            raise ValueError(f'A scale of shape {tuple(log_l.shape)} for rows {tuple(leading)} '
                             f'of {image.gram.n_in} inputs.')
        l = log_l.reshape(-1, image.gram.n_in).exp().to(rows)
        return gamma_norm(image, rows, l).reshape(leading)
    value = gamma_norm(image, rows)
    if image.perron_iterations and image.input_norm == 2:
        with torch.no_grad():
            _, product = image.gram.gamma(rows, d)
            l, best, chosen = torch.ones_like(product), value.detach(), torch.ones_like(product)
            for _ in range(image.perron_iterations):
                l = perron_step(l, product)
                gamma, product = image.gram.gamma(rows, d, l)
                top = gamma.amax(-1)
                better = top < best
                best = torch.where(better, top, best)
                chosen = torch.where(better[:, None], l, chosen)
        # The best scale found, evaluated with its gradient.
        value = torch.minimum(value, gamma_norm(image, rows, chosen))
    return value.reshape(leading)
