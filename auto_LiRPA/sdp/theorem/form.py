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
"""Two forms of a layer that bound the term .5 sum_i m_i (z_i - zhat_i)^2.

The term comes from the local bound in theorem/general.py. `EllipsoidForm` bounds it over
ellipsoids (Theorem 1 of "Semidefinite Bound Propagation"), and `AffineImageForm` over the affine
image of the input set (Theorem 3 of "Affine-Image Propagation"; for ReLU, Corollary 1 there, in
theorem/relu.py). With one ball E(zhat, rho ||W||_2) and lambda_i = lambda_z, the two coincide.
"""

from dataclasses import dataclass

import torch

from . import general as theorem
from .gram import AffineImage, ConvGram, DenseGram, image_term


@dataclass(frozen=True)
class EllipsoidForm:
    """Theorem 1: the term is `sum_k eta_k`, the first multiplier eliminated (eq. 5)."""

    first_free = 1       # eta holds the multipliers from this ellipsoid on
    eliminated = 0       # the ellipsoid whose multiplier is eliminated

    def term(self, m, d, eta, log_l=None):
        """Return `(term, eta_all)`: `h` loses `term / 2`; `eta_all` is `[..., K]`."""
        eta = theorem.ellipsoid_multipliers(m, d, eta)
        return eta.sum(-1), eta

    def cast(self, cast):
        """Return the form with `cast` applied to its tensors: itself, as it has none."""
        return self

    def export(self, expand, leading):
        """Return the stored fields, `{field: tensor [spec, batch, ...]}`: none."""
        return {}

    def on_patch(self, cut_input, link):
        """Return the form of the layer on the patches of a job (problem.py)."""
        return self

    def rescale_free(self, eta, old_d, new_d):
        """Scale the free `eta` in place so that they cover the same `m` on new ellipsoids.

        Each is multiplied by the largest `(new / old semi-axis)^2` of its ellipsoid, rounded
        up; zeros stay zero, and zero axes (fixed coordinates) are left out of the ratio.
        """
        overlap = min(old_d.shape[-2], new_d.shape[-2])
        if overlap > 1:
            old_d = old_d[..., :overlap, :].double()
            ratio = torch.where(old_d > 0, new_d[..., :overlap, :].double() / old_d,
                                torch.zeros_like(old_d)).square().amax(-1)
            old_eta = eta[..., : overlap - 1]
            scaled = (old_eta.double() * ratio[..., 1:]).to(old_eta)
            eta[..., : overlap - 1] = torch.where(
                old_eta == 0, torch.zeros_like(scaled),
                torch.nextafter(scaled, torch.full_like(scaled, torch.inf)))
        return eta


@dataclass(frozen=True)
class AffineImageForm:
    """Theorem 3: the term is `sum_k eta_k + ||gamma(M)||`, all `K` multipliers free.

    `M = diag(d) W^T diag(r) W diag(d)` for `r = m - sum_k eta_k d_k^-2`, either sign.
    `image` is a theorem.gram.AffineImage, whose input centre must map to the layer centre.
    """

    image: AffineImage
    first_free = 0
    eliminated = None

    def term(self, m, d, eta, log_l=None):
        """Return `(term, eta)`: `h` loses `term / 2`; `eta` is `[..., K]` or None.

        `r = m - sum_k eta_k d_k^-2` is zero at a neuron with a zero semi-axis in any
        ellipsoid (it is fixed at the centre).
        """
        count = d.shape[-2]
        positive = d > 0
        moving = positive.all(dim=-2)
        if count:
            if eta is None or eta.shape[-1] != count:
                raise ValueError(f'{count} ellipsoids need {count} multipliers.')
            inverse_square = torch.where(
                positive & moving.unsqueeze(-2),
                torch.where(positive, d, torch.ones_like(d)).square().reciprocal(),
                torch.zeros_like(d))
            covered = (eta.unsqueeze(-1) * inverse_square).sum(dim=-2)
            total = eta.sum(-1)
        else:
            eta, covered, total = None, torch.zeros_like(m), m.sum(-1) * 0
        r = torch.where(moving, m, torch.zeros_like(m)) - covered
        return total + image_term(r, self.image, log_l), eta

    def cast(self, cast):
        """Return the form with `cast` applied to `W` (or `K`) and `d`."""
        image = self.image
        return AffineImageForm(image._replace(gram=image.gram.cast(cast), d=cast(image.d)))

    def export(self, expand, leading):
        """Return the image as stored tensors.

        `W` or the kernel, the same for every row, is stored as a broadcast view.
        """
        image, gram = self.image, self.image.gram
        record = dict(
            image_d=expand(image.d, 1),
            image_settings=image.d.new_tensor(
                [0. if image.input_norm == 2 else 1., image.perron_iterations]).expand(*leading, 2))
        if isinstance(gram, DenseGram):
            record['image_W'] = expand(gram.W, 2)
        else:
            record['image_K'] = expand(gram.K, 4)
            record['image_geometry'] = image.d.new_tensor(
                [*gram.stride, *gram.padding, *gram.output_padding, *gram.input_shape,
                 *gram.output_shape]).expand(*leading, 12)
        return record

    def on_patch(self, cut_input, link):
        """Return the image on the patches of a job.

        Its convolution acts between the patches, and the input set is cut to them (the padding
        gets `d = 0`, which leaves it out of `M`).
        """
        return AffineImageForm(self.image._replace(gram=ConvGram.of(link),
                                                   d=cut_input(self.image.d)))

    def rescale_free(self, eta, old_d, new_d):
        """Return `eta` unchanged: all multipliers are free, and any value gives a bound."""
        return eta


def layer_form(settings, k, link, input_set):
    """Return the form of layer `k` (0-based), as settings.FormSettings chooses it.

    Args:
        settings: settings.FormSettings.
        k: Index of the layer.
        link: The affine map in front of the layer (graph.Segment).
        input_set: `(d [batch, n_in], reduction)` of the input of `link`; used only by the
            affine-image form.

    Returns:
        An `EllipsoidForm` or `AffineImageForm`.
    """
    if not settings.affine_image_at(k):
        return EllipsoidForm()
    d, reduction = input_set
    gram = DenseGram(link.weight()) if link.dense else ConvGram.of(link)
    return AffineImageForm(AffineImage(gram, d[None], 2 if reduction == 'max' else float('inf'),
                                       settings.perron_iterations, settings.learn_scale))


def restore_form(get):
    """Return the form stored by `export`.

    `get(field)` returns a stored tensor `[spec, batch, ...]`, or None if it is not stored.
    """
    d = get('image_d')
    if d is None:
        return EllipsoidForm()
    settings = get('image_settings').flatten(0, -2)[0]
    input_norm = 2 if float(settings[0]) == 0 else float('inf')
    W = get('image_W')
    if W is not None:
        gram = DenseGram(W.flatten(0, -3)[0])
    else:
        g = [int(v) for v in get('image_geometry').flatten(0, -2)[0].tolist()]
        gram = ConvGram(get('image_K').flatten(0, -5)[0], g[:2], g[2:4], g[4:6], g[6:9], g[9:12])
    return AffineImageForm(AffineImage(gram, d, input_norm, int(settings[1])))

