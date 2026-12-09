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
"""Bound-term rows of the optimizers: the diagonal r that a layer leaves for its form.

In `split_pdhg.SplitBoundProblem`, entry j of a row is u_j^2 r_j with the scale u (`units`), and
the term is the support function of the set of its dual variable:

    EllipsoidRows    ellipsoid form; u is the semi-axes of the first ellipsoid.
    MatrixRows       affine-image form with a matrix dual (split-PDHG, Linear layers).
    PatchesRows      affine-image form with a patches matrix dual (split-PDHG, Conv2d layers).
    GramRows         affine-image form evaluated by theorem.gram (Adam, Linear or Conv2d).
"""

import torch
import torch.nn.functional as F

from ..theorem import general as theorem
from ..theorem.form import EllipsoidForm
from ..theorem.gram import DenseGram, gamma_norm, perron_step


def layer_rows(layer, split, matrix_dual):
    """Return the rows of `layer` in the problem `split`; `matrix_dual` for split-PDHG."""
    form = layer.form
    if isinstance(form, EllipsoidForm):
        return EllipsoidRows(split.expand(layer.domain.d[..., 0, :], 1))
    image = form.image
    d = torch.broadcast_to(image.d, (*split.leading, image.d.shape[-1]))
    moving = _moving_coordinates(layer, split)
    if matrix_dual and not isinstance(image.gram, DenseGram):
        gram = image.gram.cast(lambda t: t.to(d.dtype))
        units = split.expand(gram.row_norms(d[0]).clamp_min(1e-12), 1)
        if moving is not None:
            units = torch.where(moving, units, torch.zeros_like(units))
        return PatchesRows(split, units, gram, d[0], image.input_norm)
    if matrix_dual:
        # With the scaled rows w_i = d * W_i, units u_i = |w_i| and unit rows v_i = w_i / u_i,
        # diag(d) W^T diag(r) W diag(d) = V^T diag(u^2 r) V. V is [batch, n, n_in]: the input set
        # does not depend on the objective.
        scaled = image.gram.W.to(d)[None] * d[0][:, None, :]
        norms = scaled.norm(dim=-1).clamp_min(1e-12)
        units = split.expand(norms, 1)
        if moving is not None:
            units = torch.where(moving, units, torch.zeros_like(units))
        return MatrixRows(split, units, scaled / norms[..., None], image.input_norm)
    # The input set does not depend on the objective: [batch, n_in], repeating over the rows.
    d = d[0]
    units = split.expand(image.gram.row_norms(d).clamp_min(1e-12), 1)
    if moving is not None:
        units = torch.where(moving, units, torch.zeros_like(units))
    return GramRows(units, image._replace(d=d))


def _moving_coordinates(layer, split):
    """Return the coordinates every ellipsoid of the layer lets move, `[rows, n]`, or None.

    A zero semi-axis fixes its coordinate, whose `m` then does not matter (as in
    theorem.form.AffineImageForm.term), so the rows give it the unit 0.
    """
    d = layer.domain.d
    if d.shape[-2] == 0:
        return None
    return split.expand((d > 0).all(-2), 1)


class EllipsoidRows:
    """Rows of the ellipsoid form: the term is the largest entry of the row (`eta_1`).

    The dual lives in `{y >= 0, sum y <= 1/2}`; `units` is `[rows, n]`.
    """

    stores_dual = True

    def __init__(self, units):
        self.units = units

    def lift(self, row):
        """Return the row as its dual block sees it: the row itself."""
        return row

    def adjoint(self, dual):
        return dual

    def value(self, row):
        """Return the term of the row, `[rows]`."""
        return row.amax(-1).clamp_min(0)

    def project(self, v, sigma):
        """Project onto `{y >= 0, sum y <= 1/2}` in the metric `sigma`.

        The result is `(v - sigma mu)_+` with the smallest `mu >= 0` that brings the sum to
        1/2, found by sorting.
        """
        ratios, order = (v / sigma).sort(-1, descending=True)
        vs, ss = v.gather(-1, order), sigma.gather(-1, order)
        threshold = (vs.cumsum(-1) - 0.5) / ss.cumsum(-1)
        active = (ratios > threshold).sum(-1, keepdim=True).clamp_min(1) - 1
        mu = threshold.gather(-1, active).clamp_min(0)
        return (v - sigma * mu).clamp_min(0)

    def start(self, row):
        """Return a smoothed maximizer of `<y, row>` over the set (the starting dual)."""
        return 0.5 * torch.softmax(torch.cat((row, row[:, :1] * 0), -1) / 0.001, -1)[:, :-1]

    def dual_units(self, like):
        """Return the size of the set per entry: the mean coordinate 1/(2 n) of the simplex."""
        return torch.full_like(like, 0.5 / like.shape[-1])

    def dual_steps(self, step, rows_m, balance):
        """Return the dual step sizes of the block: the diagonal ones as they are."""
        return step

    def gamma_step_weight(self, sigma):
        """Return the dual step that weighs the row in GammaBlockMetric."""
        return sigma


class GramRows:
    """Rows of the affine-image form, evaluated without forming `M` (Adam only).

    The scale `l` of `M` is `exp(log_l)` when the optimizer attaches `log_l`
    `[rows, n_in]` (`attach`); else with `perron_iterations` every evaluation takes one
    power step of `l` from the evaluation before; else `l = 1`.
    """

    stores_dual = False

    def __init__(self, units, image):
        self.units, self.image, self.l = units, image, None
        self.scale = units.square()
        self.last_row, self.last_value = None, None
        # Set by the optimizer when lambda and eta of the layer are held (a child domain).
        self.fixed = False
        self.log_l, self.smoothing = None, 0.0

    def attach(self, log_l, smoothing):
        """Evaluate at `l = exp(log_l)` (None: as before), smoothing the largest row.

        `smoothing` smooths the gradient of the largest row (theorem.gram.gamma_norm).
        """
        self.log_l, self.smoothing = log_l, smoothing
        self.last_row, self.last_value = None, None

    def lift(self, row):
        return row

    def value(self, row):
        """Return `||gamma(M)||` for the row `u^2 r`, `[rows]`.

        The value is differentiable in the row and in a learned scale. A fixed row is not
        differentiated, and is not evaluated again while it and the scale do not change.
        """
        if self.fixed:
            row = row.detach()
        moving = self.log_l is not None and self.log_l.requires_grad
        if (not row.requires_grad and not moving and self.last_row is not None
                and self.last_row.shape == row.shape and torch.equal(self.last_row, row)):
            return self.last_value
        value = self._value(row)
        if not row.requires_grad and not moving:
            self.last_row, self.last_value = row.detach().clone(), value.detach()
        return value

    def _value(self, row):
        r = torch.where(self.scale > 0, row / self.scale.clamp_min(1e-24), torch.zeros_like(row))
        image = self.image
        if self.log_l is not None:
            return gamma_norm(image, r, self.log_l.exp(), self.smoothing)
        if image.perron_iterations and image.input_norm == 2:
            with torch.no_grad():
                if self.l is None or self.l.shape[0] != r.shape[0]:
                    self.l = torch.ones(r.shape[0], image.gram.n_in).to(r)
                product = image.gram.gamma(r.detach(), image.d, self.l)[1]
                self.l = perron_step(self.l, product)
            return gamma_norm(image, r, self.l, self.smoothing)
        return gamma_norm(image, r, None, self.smoothing)

    def _no_dual(self, *args):
        raise NotImplementedError('GramRows has no dual: it is for the Adam optimizer.')

    adjoint = project = start = dual_units = dual_steps = gamma_step_weight = _no_dual


class MatrixRows:
    """Rows of the affine-image form with a matrix dual (split-PDHG).

    The block is `M = V^T diag(row) V`, flattened to `[rows, n_in^2]`, with `V`
    `[batch, n, n_in]` the unit rows of `diag(d) W`; its dual lives in the set of
    `project_gamma_dual`. For the step sizes, `reach = (sum_j |V_ij|)^2` is the sum of
    column `i` of the map, and `spread = sum_jk |V_ij| |V_ik| R_jk` (`R = |V|^T |V|`) bounds
    how much the row of neuron `i` weighs in the dual metric.
    """

    stores_dual = False

    def __init__(self, split, units, V, input_norm):
        self.leading, self.count = split.leading, split.rows
        self.units, self.V, self.input_norm = units, V, input_norm
        absolute = V.abs()
        gram = torch.einsum('bij,bik->bjk', absolute, absolute)
        self.reach = split.expand(absolute.sum(-1).square(), 1)
        self.spread = split.expand(torch.einsum('bij,bjk,bik->bi', absolute, gram, absolute), 1)

    def lift(self, row):
        """`V^T diag(row) V`, flattened to `[rows, n_in^2]`."""
        spec, batch = self.leading
        matrix = torch.einsum('sbi,bij,bik->sbjk', row.reshape(spec, batch, -1), self.V, self.V)
        return matrix.reshape(self.count, -1)

    def adjoint(self, dual):
        r"""Apply the transpose of `lift`: `diag(V Y V^T)` for a matrix dual `Y`."""
        spec, batch = self.leading
        n_in = self.V.shape[-1]
        Y = dual.reshape(spec, batch, n_in, n_in)
        return torch.einsum('bij,sbjk,bik->sbi', self.V, Y, self.V).reshape(self.count, -1)

    def value(self, lifted):
        """Return the term: the norm of the row bounds of the lifted block, `[rows]`."""
        n_in = self.V.shape[-1]
        gamma = theorem.gamma(lifted.reshape(self.count, n_in, n_in))
        return gamma.amax(-1) if self.input_norm == 2 else gamma.sum(-1)

    def project(self, v, sigma):
        """Project onto the matrix set (the metric is one number per row)."""
        n_in = self.V.shape[-1]
        return project_gamma_dual(
            v.reshape(self.count, n_in, n_in), self.input_norm).reshape(self.count, -1)

    def start(self, lifted):
        """Return the starting matrix dual: zero."""
        return torch.zeros_like(lifted)

    def dual_units(self, like):
        """Return the dual sizes: a column reaches `reach` entries of size about 1/(2 n_in)."""
        return self.reach * (0.5 / self.V.shape[-1])

    def dual_steps(self, step, rows_m, balance):
        """Return one dual step per row, since the projection needs an isotropic metric.

        The step is the smallest entry step `0.9 u / (balance R_jk)`, with
        `R_jk = sum_i |V_ij| |V_ik| rows_m_i` and `u = 1/(2 n_in)`.
        """
        spec, batch = self.leading
        absolute = self.V.abs()
        reach = torch.einsum(
            'bij,sbi,bik->sbjk', absolute, rows_m.reshape(spec, batch, -1), absolute)
        largest = reach.reshape(self.count, -1).amax(-1, keepdim=True)
        step = 0.9 * (0.5 / self.V.shape[-1]) / balance / largest.clamp_min(1e-12)
        return step.expand(-1, self.V.shape[-1] ** 2).contiguous()

    def gamma_step_weight(self, sigma):
        """Return one step per row, spread over the entries the row of each neuron reaches."""
        return sigma[:, :1] * self.spread


class PatchesRows:
    """Rows of the affine-image form on a Conv2d layer, with a patches-form matrix dual.

    `MatrixRows` (split-PDHG) with `M` and its dual kept as patches: two inputs interact
    only if one patch of the kernel covers both, so every input has `c_in p_h p_w` entries. Both
    are in the layout of the library's `Patches` with the rows first
    (theorem.gram.ConvGram.gram_patches), `[rows, c_in, h, w, c_in, p_h, p_w]` flattened.
    Entries whose second input is off the image or has `d = 0` stay zero. The row of neuron
    `i` is `u_i^2 r_i`, `u` the row norms of `W diag(d)`, and
    `M = diag(d) W^T diag(r) W diag(d)`.
    """

    stores_dual = False

    def __init__(self, split, units, gram, d, input_norm):
        self.leading, self.count = split.leading, split.rows
        self.units, self.gram, self.input_norm = units, gram, input_norm
        if d.shape[0] > 1 and bool((d == d[:1]).all()):
            d = d[:1]   # one input set for every batch element (the domains of one instance)
        self.m = d.shape[0]
        c_in, height, width = gram.input_shape
        ph, pw = gram.patch_size
        self.n_in = gram.n_in
        self.shape = (c_in, height, width, c_in, ph, pw)
        # d_p d_q for the inputs p and q of each entry, [m, c_in, h, w, c_in, p_h, p_w].
        self.scale = (d.reshape(self.m, c_in, height, width, 1, 1, 1)
                      * gram.input_patches(d).unsqueeze(1))
        norms = gram.row_norms(d)
        self.inverse_square = torch.where(norms > 1e-12, norms.square().reciprocal(),
                                          torch.zeros_like(norms))
        # The entry of an input with itself: input channel c, at the centre of its patch.
        self.channels = torch.arange(c_in, device=d.device)
        self.centres = self.channels * ph * pw + (ph // 2) * pw + pw // 2
        self.diagonal_index = self.centres.repeat_interleave(height * width)
        # For the step sizes, as MatrixRows with V = diag(1/u) W diag(d):
        # reach = (sum_j |V_ij|)^2 and spread = sum_jk |V_ij| |V_ik| R_jk with R = |V|^T |V|.
        row_sums = F.conv2d(d.reshape(self.m, c_in, height, width), gram.K.abs(),
                            stride=gram.stride, padding=gram.padding).flatten(1)
        self.reach = self._rows(row_sums.square() * self.inverse_square)
        R = self.scale * gram.gram_patches(self.inverse_square, absolute=True)
        self.spread = self._rows(self.inverse_square * gram.gram_patches_transpose(
            self.scale * R, absolute=True))

    def _rows(self, value):
        """Repeat `value` `[m, n]` for every row (objective-major)."""
        return value.repeat(self.count // self.m, 1) if self.m > 1 else value.expand(self.count, -1)

    def _scaled(self, value):
        """Multiply `value` `[rows, ...]` in patches form by `d_p d_q`."""
        return (value.reshape(-1, self.m, *self.shape) * self.scale).reshape(
            self.count, *self.shape)

    def _over_squares(self, value):
        """Return `value / u^2`, `[rows, n]`."""
        return (value.reshape(-1, self.m, value.shape[-1]) * self.inverse_square).reshape(
            self.count, -1)

    def lift(self, row):
        """Return `M = diag(d) W^T diag(row / u^2) W diag(d)` in patches form."""
        return self._scaled(self.gram.gram_patches(self._over_squares(row))).reshape(self.count, -1)

    def adjoint(self, dual):
        """Apply the transpose of `lift`: `diag(V Y V^T)` for a dual `Y` in patches form."""
        Y = self._scaled(dual.reshape(self.count, *self.shape))
        return self._over_squares(self.gram.gram_patches_transpose(Y))

    def value(self, lifted):
        """Return the term: the norm of the row bounds of the lifted block, `[rows]`."""
        c_in, height, width = self.shape[:3]
        M = lifted.reshape(self.count, c_in, height, width, -1)
        index = self.centres.view(1, c_in, 1, 1, 1).expand(self.count, -1, height, width, 1)
        diagonal = M.gather(-1, index)[..., 0]
        gamma = (M.abs().sum(-1) - diagonal.abs() + diagonal).clamp_min(0).flatten(1)
        return gamma.amax(-1) if self.input_norm == 2 else gamma.sum(-1)

    def project(self, v, sigma):
        """Project onto the set of `project_gamma_dual` (one step per row).

        The projection goes row by row of the inputs: with the rows first, the patch of each
        input is the last axis.
        """
        Y = v.reshape(self.count, self.n_in, -1)
        index = self.diagonal_index[None, :, None].expand(self.count, -1, 1)
        diagonal = Y.gather(-1, index)[..., 0]
        level = gamma_dual_level(diagonal, Y.abs().scatter(-1, index, 0.), self.input_norm)
        projected = torch.maximum(torch.minimum(Y, level[..., None]), -level[..., None])
        return projected.scatter(-1, index, level[..., None]).reshape(self.count, -1)

    def start(self, lifted):
        """Return the starting dual: zero."""
        return torch.zeros_like(lifted)

    def dual_units(self, like):
        """Return the dual sizes: a column reaches `reach` entries of size about 1/(2 n_in)."""
        return self.reach * (0.5 / self.n_in)

    def dual_steps(self, step, rows_m, balance):
        """Return one dual step per row, as `MatrixRows.dual_steps`.

        The step is `0.9 u / (balance max R_jk)` with `R_jk = sum_i |V_ij| |V_ik| rows_m_i`
        and `u = 1/(2 n_in)`.
        """
        reach = self._scaled(self.gram.gram_patches(self._over_squares(rows_m), absolute=True))
        largest = reach.reshape(self.count, -1).amax(-1, keepdim=True)
        step = 0.9 * (0.5 / self.n_in) / balance / largest.clamp_min(1e-12)
        return step.expand(-1, reach[0].numel()).contiguous()

    def gamma_step_weight(self, sigma):
        """Return one step per row, spread over the entries the row of each neuron reaches."""
        return sigma[:, :1] * self.spread


# ----------------------------------------------------------------------
# The dual of `||gamma(M)||`
# ----------------------------------------------------------------------
def _gamma_level(diagonal, prefix):
    """Return the level `p` of each row in the projection, `[..., n]`.

    `p >= 0` minimizes `(p - d)^2 / 2 + sum_k [b_k - p]_+^2 / 2` for the diagonal `d` and
    the off-diagonal magnitudes `b` (`prefix`: their cumulative sums, largest first); it is
    the largest candidate `(d + S_m) / (m + 1)`.
    """
    count = torch.arange(2, prefix.shape[-1] + 2, dtype=prefix.dtype, device=prefix.device)
    return torch.maximum(diagonal, ((diagonal[..., None] + prefix) / count).amax(-1)).clamp_min(0)


def gamma_dual_level(diagonal, magnitude, input_norm, steps=12):
    """Return the diagonal `p` `[rows, N]` of the projection of `project_gamma_dual`.

    The inputs are the diagonal `[rows, N]` and the off-diagonal magnitudes `[rows, N, k]` of
    each row of the dual, in any order; zeros, such as the diagonal's own place, do not change it.
    """
    prefix = magnitude.sort(-1, descending=True).values.cumsum(-1)
    if input_norm != 2:
        return _gamma_level(diagonal, prefix).clamp_max(0.5)
    dtype = diagonal.dtype
    count = torch.arange(1, prefix.shape[-1] + 2, dtype=dtype, device=diagonal.device)
    shift = diagonal.new_zeros(diagonal.shape[0], 1)
    for _ in range(steps):
        shifted = diagonal - shift
        candidates = torch.cat((shifted[..., None], shifted[..., None] + prefix), -1) / count
        best, index = candidates.max(-1)
        level = best.clamp_min(0)
        excess = level.sum(-1, keepdim=True) - 0.5
        slope = ((level > 0).to(dtype) / (index + 1).to(dtype)).sum(-1, keepdim=True)
        shift = shift + torch.where(excess > 0, excess / slope.clamp_min(1e-30),
                                    torch.zeros_like(excess))
    level = _gamma_level(diagonal - shift, prefix)
    total = level.sum(-1, keepdim=True)
    return torch.where(total > 0.5, level * (0.5 / total.clamp_min(1e-30)), level)


def project_gamma_dual(value, input_norm, steps=12):
    """Project `value` `[rows, n, n]` onto the set of the matrix dual `Y`.

    The set, whose support function is half the norm of `gamma`, is

        ball or ellipsoid:  {Y : |Y_jk| <= Y_jj for k != j,  sum_j Y_jj <= 1/2}
        box:                {Y : |Y_jk| <= Y_jj <= 1/2}.

    Row `j` gets the diagonal `p_j` (`_gamma_level`) and its off-diagonal entries
    clipped to `[-p_j, p_j]`. On an input box `p` is capped at 1/2. On a ball or ellipsoid
    `steps` Newton steps (a fixed number, for CUDA graphs) approach the multiplier of
    `sum_j p_j <= 1/2` from below, and levels that still sum to more than 1/2 are scaled down
    to it. It need not be exact: the dual only steers the iterations.
    """
    diagonal = value.diagonal(dim1=-2, dim2=-1)
    magnitude = value.abs()
    magnitude.diagonal(dim1=-2, dim2=-1).zero_()
    level = gamma_dual_level(diagonal, magnitude, input_norm, steps)
    projected = torch.maximum(torch.minimum(value, level[..., None]), -level[..., None])
    projected.diagonal(dim1=-2, dim2=-1).copy_(level)
    return projected
