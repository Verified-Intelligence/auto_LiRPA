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
"""Assemble the layers of a fresh SDP-CROWN call from the domain, constraints and theorem.

`DomainBuilder` gives each layer its centre zhat and ellipsoids and each activation its
constraints, `theorem.form.layer_form` gives the form of the layer, and `LayerAssembler` puts them
together.
"""

import torch

from . import affine_image
from .ellipsoids import propagate
from ..theorem.form import EllipsoidForm, layer_form
from ..problem import ActivationConstraints, LayerDomain, SDPLayer
from .input_set import root_domain
from ..settings import DTYPE


def layer_record(node, link, zhat, d, sectors, quadratic_bounds, spec, form=EllipsoidForm()):
    """Return one activation layer as a problem.SDPLayer, its constraints expanded to `spec` rows.

    Args:
        node: The activation node.
        link: The affine map in front of the layer.
        zhat: Centre of the layer, `[1, batch, n]`.
        d: Semi-axes of its ellipsoids, `[1, batch, K, n]`.
        sectors: theorem.general.Sectors or None, with a spec axis of 1 or `spec`.
        quadratic_bounds: theorem.general.QuadraticBounds, with a spec axis of 1 or `spec`.
        spec: Number of objectives.
        form: The theorem.form form of the layer.
    """
    def per_objective(value):
        # [1 or spec, batch, n, k] -> [spec, batch, n, k], as its own tensor
        if value is None:
            return None
        return torch.broadcast_to(value, (spec, *value.shape[1:])).clone()

    quadratic_bounds = quadratic_bounds._replace(**{
        name: per_objective(getattr(quadratic_bounds, name))
        for name in ('C_lower', 'P_lower', 'Q_lower',
                     'C_upper', 'P_upper', 'Q_upper')})
    if sectors is not None:
        sectors = type(sectors)(*(per_objective(value) for value in sectors))
    return SDPLayer(
        name=node.name, link=link,
        constraints=ActivationConstraints(quadratic_bounds, sectors),
        domain=LayerDomain(zhat, d),
        form=form, split_layer_name=node.inputs[0].name)


class DomainBuilder:
    """Builder of the domain (centre and ellipsoids) of every layer of a fresh call.

    `settings` is settings.DomainSettings and `links` are the links in front of the
    activation layers. The generator sets start from the intervals stored on the nodes.
    """

    def __init__(self, net, links, settings):
        self.net, self.links, self.settings = net, links, settings
        self.activations = net.get_enabled_alpha_activations()
        # Generator sets on the intervals of the nodes and the first ellipsoid of every layer.
        self.first = self.generator = None
        if settings.needs_generator:
            self.first, self.generator = propagate(net, {
                n.inputs[0].name: (n.inputs[0].lower, n.inputs[0].upper)
                for n in self.activations})
        # {layer index: (centre, semi-axes)}, `[batch, n]`, of the first ellipsoids built so
        # far; the input set 'ellipsoid' of the next layer is made from them.
        self.first_ellipsoids = {}
        # Naive radii of the input sets (input set 'ball') and of the preactivations
        # (ellipsoid 'ball').
        self.rho_x = self.rho_z = None
        if (settings.center == 'image' and settings.input_set == 'ball'
                or 'ball' in settings.ellipsoids):
            root = net[net.root_names[0]]
            _, radius, norm = root_domain(root.perturbation, root.value, dtype=DTYPE)
            # A box enters the naive propagation as the ball around it.
            eps = radius if norm == 2 else radius.norm(dim=-1)
            lipschitz = [node.sdp_activation_lipschitz for node in self.activations]
            self.rho_x, self.rho_z = affine_image.naive_radii(links, lipschitz, eps)

    def layer(self, k, intervals):
        """Return the domain of layer `k` on `intervals`, and the input set of its link.

        Centre 'image' is `W xhat + b` for the centre `xhat` of the input set of the link
        (the network input, a naive ball, or `ellipsoid_input`); centre 'generator' is
        the centre of the generator set.

        Args:
            k: Index of the layer.
            intervals: `{activation name: (lower, upper)}`, `[batch, n]`.

        Returns:
            `(domain, input_set)`: a problem.LayerDomain (centre `[1, batch, n]`, ellipsoids
            `[1, batch, K, n]`) and, for centre 'image', `(d [batch, n_in], reduction)`,
            else None.
        """
        node = self.activations[k]
        input_set = None
        if self.settings.center == 'image':
            if k > 0 and self.settings.input_set == 'ellipsoid':
                center, d, reduction = self.ellipsoid_input(k, intervals)
            else:
                center, d, reduction = affine_image.input_set(
                    self.net, self.activations, self.links, k, self.rho_x)
            zhat = self.links[k].forward(center).to(DTYPE)[None]
            input_set = (d, reduction)
        else:
            zhat = self.first[node.name].center.flatten(1).unsqueeze(0).to(DTYPE)
        d = self.ellipsoids(k, zhat)
        if d.shape[-2]:
            self.first_ellipsoids[k] = (zhat[0], d[0, :, 0])
        return LayerDomain(zhat, d), input_set

    def ellipsoid_input(self, k, intervals):
        """Return the input set 'ellipsoid' of link `k >= 1`: `(center, axes, 'max')`.

        The first ellipsoid `E(zhat, d)` of layer `k - 1` through its activation,
        `E(sigma(zhat), d L)` with the secant slopes `L` on the current interval
        (domain.affine_image.activation_ellipsoid). The ellipsoid built last is used (one
        built on an older, wider interval is still valid), and it is built here if missing.
        """
        if k - 1 not in self.first_ellipsoids:
            self.layer(k - 1, intervals)
        if k - 1 not in self.first_ellipsoids:
            raise NotImplementedError(
                'The input set ellipsoid needs an ellipsoid in the layer before.')
        center, d = self.first_ellipsoids[k - 1]
        previous = self.activations[k - 1]
        lower, upper = intervals[previous.name]
        xhat, d = affine_image.activation_ellipsoid(
            previous, center, d, lower.flatten(1).to(DTYPE), upper.flatten(1).to(DTYPE))
        return xhat, d, 'max'

    def ellipsoids(self, k, zhat):
        """Return the semi-axes `[1, batch, K, n]` of the ellipsoids of layer `k`.

        The ellipsoids are centred at `zhat`, one per entry of `DomainSettings.ellipsoids`:
        'generator-first' is the first ellipsoid of the generator set; 'generator' its row-norm
        shape, scaled to contain the set around `zhat`; 'ball' the naive ball of SDP-CROWN, its
        radius enlarged by the distance between the centres.
        """
        batch, width = zhat.shape[1:]
        node = self.activations[k]
        columns = []
        for kind in self.settings.ellipsoids:
            if kind == 'generator-first':
                columns.append(self.first[node.name].d.flatten(1).to(DTYPE))
                continue
            if kind == 'ball':
                nominal = self.net.get_forward_value(node.inputs[0]).flatten(1).to(DTYPE)
                radius = torch.as_tensor(self.rho_z[k], dtype=DTYPE, device=zhat.device)
                radius = radius.reshape(-1) + (zhat[0] - nominal).norm(dim=-1)
                radius = torch.nextafter(radius, torch.full_like(radius, torch.inf))
                columns.append(radius[:, None].expand(batch, width))
                continue
            generator = self.generator
            shape = generator.row_shape(node.inputs[0])[1].flatten(1)
            enclosed, records = generator.enclose(
                node.inputs[0], zhat[0], shape.to(zhat), preserve_center=True,
                allow_expansion=True)
            # A single-point set has shape zero, which enclose cannot scale: enclose it exactly.
            point_d, point = generator.point_enclosure(node.inputs[0], zhat[0])
            if enclosed is None or not all(
                    record['accepted'] or bool(point[index])
                    for index, record in enumerate(records)):
                raise NotImplementedError(f'{node.name}: no {kind} ellipsoid around the centre.')
            columns.append(torch.where(point[:, None], point_d.flatten(1).to(DTYPE),
                                       enclosed[1].flatten(1).to(DTYPE)))
        if not columns:
            return zhat.new_zeros(1, batch, 0, width)
        return torch.stack(columns, -2)[None]


class LayerAssembler:
    """Assembler of the layers of a fresh call: domain, constraints and theorem of each layer.

    `settings` is settings.SDPSettings.
    """

    def __init__(self, net, links, settings):
        self.net, self.links, self.settings = net, links, settings
        self.activations = net.get_enabled_alpha_activations()
        self.domains = DomainBuilder(net, links, settings.domain)

    @property
    def generator(self):
        """The generator sets on the starting intervals (None if not needed)."""
        return self.domains.generator

    def layer(self, k, intervals, spec, start=None, plane_count=0):
        """Return layer `k` on `intervals` as a problem.SDPLayer.

        The constraints are those of the activation (`node.sdp_constraints`) anchored at the
        centre of the domain, with the CROWN lines of `node.sdp_lines` for `spec` objectives
        (for ReLU the alpha-CROWN slopes of `start`) and `plane_count` extra lines per neuron.

        Args:
            k: Index of the layer.
            intervals: `{activation name: (lower, upper)}`, `[batch, n]`.
            spec: Number of objectives.
            start: Name of the start node whose alpha gives the CROWN lines, or None.
            plane_count: Extra lines per neuron.
        """
        node, link = self.activations[k], self.links[k]
        lower, upper = intervals[node.name]
        domain, input_set = self.domains.layer(k, intervals)
        lines = node.sdp_lines(spec, lower, upper, start)
        sectors, quadratic_bounds = node.sdp_constraints(
            lower, upper, domain.zhat, lines, plane_count=plane_count)
        form = layer_form(self.settings.form, k, link, input_set)
        return layer_record(node, link, domain.zhat, domain.d, sectors, quadratic_bounds, spec,
                             form=form)
