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
"""Data of one SDP-CROWN problem, shared by both optimizers.

The network is a chain x --link 1--> z_1 --sigma--> y_1 ... y_L --head--> out, and a problem bounds
c^T y_L + constant from below over the input set. Layer tensors are flattened to n neurons and
broadcast over the leading [spec, batch] dimensions. The patches-mode classes at the end bound the
neurons of a convolutional layer on their receptive fields.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math
from typing import Optional, NamedTuple

import torch
from torch import Tensor

from ..operators.convolution import BoundConv
from ..patches import (Patches, create_valid_mask, inplace_unfold, maybe_unfold_patches,
                       unify_shape)
from .domain.ellipsoids import GeneratorGeometry, GeneratorState
from .graph import POINTWISE, RESHAPES, PatchSegment, _per_output, per_channel
from .theorem import general as theorem
from .theorem.form import EllipsoidForm


# ----------------------------------------------------------------------
# The multipliers of one layer
# ----------------------------------------------------------------------
@dataclass
class LayerMultipliers:
    """The multipliers of one activation layer, as theorem/general.py takes them.

    Tensors are `[spec, batch, ...]`. `Gamma_lower`, `Gamma_upper` >= 0 are `[..., n, q]`,
    the last pair for the range of sigma; the sector multipliers `Lambda` >= 0, `e`, `Omega`
    are `[..., n, s]`; `eta` >= 0 of ellipsoids 1 .. K-1 is `[..., K-1]` (`[..., K]` with
    an affine image); `split_beta` >= 0 of the splits is `[..., splits]`. The `*_dual` fields
    are PDHG dual variables, kept only so that a later run can continue from them.
    """

    Gamma_lower: Tensor
    Gamma_upper: Tensor
    Lambda: Optional[Tensor] = None
    e: Optional[Tensor] = None
    Omega: Optional[Tensor] = None
    allocation_dual: Optional[Tensor] = None
    geometry_dual: Optional[Tensor] = None
    eta: Optional[Tensor] = None
    split_beta: Optional[Tensor] = None
    split_root_dual: Optional[Tensor] = None
    split_anchor_dual: Optional[Tensor] = None
    # Adam on ReLU: g and tau minus the CROWN choice for their c, [..., n, 2] (theorem/relu.py).
    relu_offset: Optional[Tensor] = None
    # Adam with learn_scale: log l of the affine image's M, [..., n_in].
    log_l: Optional[Tensor] = None

    def clone(self) -> "LayerMultipliers":
        """A copy whose tensors are detached clones; None fields stay None."""
        return LayerMultipliers(
            **{
                field.name: (
                    None if (value := getattr(self, field.name)) is None else value.detach().clone()
                )
                for field in fields(self)
            }
        )


# ----------------------------------------------------------------------
# The records: one layer, and the whole problem
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ActivationConstraints:
    """What the activation of a layer satisfies on the box the constraints were built for.

    `quadratic_bounds` is a `theorem.general.QuadraticBounds` `[..., n, q]` (the last pair
    is the range of sigma), `sectors` a `theorem.general.Sectors` `[..., n, s]` or None.
    """

    quadratic_bounds: theorem.QuadraticBounds
    sectors: Optional[theorem.Sectors] = None


@dataclass(frozen=True)
class LayerDomain:
    """Where the preactivations of a layer lie, as the sets a theorem uses.

    `zhat` `[..., n]` is the point the quadratic term is written around. `d`
    `[..., K, n]` are the semi-axes of `K >= 0` ellipsoids around `zhat` that contain the
    reachable preactivations (0: a fixed coordinate).
    """

    zhat: Tensor
    d: Tensor


@dataclass(frozen=True)
class SDPLayer:
    """One activation layer of a problem: its link, constraints, domain and theorem.

    `link` maps the output of the layer before to this preactivation (graph.Segment, or
    graph.PatchSegment on patches); `form` is theorem.form.EllipsoidForm or AffineImageForm
    (then `domain.zhat` must be the image of the input centre). `split_layer_name` is the
    preactivation node that holds the splits; split `j` of
    `split_beta_params = (location, sign, threshold)`, each `[batch, splits]`, states
    `sign * (z[location] - threshold) >= 0`, and sign 0 marks padding.
    """

    name: str
    link: object
    constraints: Optional[ActivationConstraints]
    domain: Optional[LayerDomain]
    form: object = EllipsoidForm()
    split_layer_name: Optional[str] = None
    split_beta_params: Optional[tuple[Tensor, Tensor, Tensor]] = None

    def with_quadratic_bounds(self, quadratic_bounds):
        """The record with other quadratic bounds."""
        return replace(
            self, constraints=replace(self.constraints, quadratic_bounds=quadratic_bounds))

    def with_sectors(self, sectors):
        """The record with other sectors (a `theorem.general.Sectors` or None)."""
        return replace(self, constraints=replace(self.constraints, sectors=sectors))

    def with_ellipsoids(self, d):
        """The record with other ellipsoids around the layer centre."""
        return replace(self, domain=replace(self.domain, d=d))


@dataclass(frozen=True)
class SDPProblem:
    """One optimization problem: bound `c^T y_L + output_bias` from below over the input set.

    The coefficient `c` `[spec, batch, n]` is passed separately. `xhat` is
    `[batch, n_x]`; `rho` is the ball radius (a number or broadcast to
    `[spec, batch]`) when `input_norm` is 2, else the box half widths `[batch, n_x]`.
    `output_bias` is a number or `[spec, batch]`.
    """

    layers: tuple[SDPLayer, ...]
    xhat: Tensor
    rho: Tensor | float
    input_norm: float = 2.0
    output_bias: Tensor | float = 0.0


# ----------------------------------------------------------------------
# Casting between precisions
# ----------------------------------------------------------------------
def cast_problem(
    problem: SDPProblem,
    output_coefficient: Tensor,
    states: dict[str, LayerMultipliers],
    dtype: torch.dtype,
) -> tuple[SDPProblem, Tensor, dict[str, LayerMultipliers]]:
    """A problem, its coefficient and its multipliers in `dtype`.

    Python numbers and the integer split locations keep their type. A narrower dtype rounds to
    nearest, not outward: the driver builds the input set in the target precision first.
    """

    def cast(value):
        """`value` in the target dtype; None stays None."""
        return None if value is None else value.to(dtype=dtype)

    converted_layers = []
    for layer in problem.layers:
        # The map reads its constants in the new dtype.
        link = layer.link if layer.link is None else layer.link.to(dtype)
        # Constraints and domain field by field (a skeleton of solve.continued_problem has
        # neither); of the split data only the floating-point tensors.
        constraints = layer.constraints
        if constraints is not None:
            sectors = constraints.sectors
            constraints = ActivationConstraints(
                type(constraints.quadratic_bounds)(
                    *(cast(value) for value in constraints.quadratic_bounds)),
                None if sectors is None else type(sectors)(*(cast(value) for value in sectors)))
        domain = layer.domain
        if domain is not None:
            domain = LayerDomain(cast(domain.zhat), cast(domain.d))
        split = layer.split_beta_params
        if split is not None:
            split = tuple(v.to(dtype) if v.is_floating_point() else v for v in split)
        converted_layers.append(
            replace(layer, link=link, constraints=constraints, domain=domain,
                    form=layer.form.cast(cast), split_beta_params=split)
        )
    # A radius or a constant given as a Python number stays a number.
    converted_problem = SDPProblem(
        tuple(converted_layers),
        cast(problem.xhat),
        (
            cast(problem.rho)
            if isinstance(problem.rho, Tensor)
            else problem.rho
        ),
        problem.input_norm,
        (
            cast(problem.output_bias)
            if isinstance(problem.output_bias, Tensor)
            else problem.output_bias
        ),
    )
    converted_states = {
        name: LayerMultipliers(
            **{field.name: cast(getattr(state, field.name)) for field in fields(state)}
        )
        for name, state in states.items()
    }
    return converted_problem, cast(output_coefficient), converted_states


# ----------------------------------------------------------------------
# A layer for theorem/general.py
# ----------------------------------------------------------------------
def theorem_inputs(layer: SDPLayer, state: LayerMultipliers):
    """The `(sectors, multipliers)` of a layer as theorem/general.py takes them.

    `sectors` is None when the state has no sector multipliers (`Lambda` None).
    """
    sectors = None
    if state.Lambda is not None:
        sectors = layer.constraints.sectors
        if sectors is None or state.e is None or any(value is None for value in sectors[:4]):
            raise ValueError(f"Layer {layer.name} has incomplete sector data.")
    multipliers = theorem.Multipliers(
        state.Gamma_lower, state.Gamma_upper, state.Lambda, state.e, state.Omega, state.eta,
        state.log_l
    )
    return sectors, multipliers


def layer_local_terms(coefficient: Tensor, layer: SDPLayer, state: LayerMultipliers):
    """Return `(m, g, h0)` of the local bound of one layer, before the ellipsoids are applied.

    The bound is

        c^T sigma(z)  >=  g^T z + h0 - .5 sum_i m_i (z_i - zhat_i)^2,

    with `c = coefficient` `[spec, batch, n]`; the range multipliers are completed first.
    `m` and `g` are `[spec, batch, n]`, `h0` is `[spec, batch]`.
    """
    sectors, multipliers = theorem_inputs(layer, state)
    Gamma_lower, Gamma_upper = theorem.complete_allocation(
        coefficient, multipliers.Omega, multipliers.Gamma_lower, multipliers.Gamma_upper
    )
    return theorem.local_terms(
        coefficient,
        layer.domain.zhat,
        sectors,
        layer.constraints.quadratic_bounds,
        multipliers._replace(Gamma_lower=Gamma_lower, Gamma_upper=Gamma_upper),
    )


# ----------------------------------------------------------------------
# Patches mode: the neurons of a convolutional layer on their receptive fields
# ----------------------------------------------------------------------
# A job on some pixels is an ordinary SDPProblem with one batch element per pixel and input set.
# A position in the padding is a neuron fixed at zero, which is exactly the padded network.
class LayerPatches(NamedTuple):
    """The patches of one layer (or of the input), as the library's `Patches` have them.

    `patches` is the coefficient of one neuron of the start layer at the output of this layer;
    only its size, stride and padding are used.
    """

    patches: Patches
    # (channels, height, width) of the layer
    layer: tuple

    @property
    def shape(self):
        """(channels, height, width) of a patch."""
        return tuple(self.patches.patches.shape[-3:])

    @property
    def size(self):
        """The number of neurons of the layer."""
        return math.prod(self.layer)


class JobPatches:
    """The patches of the pixels of one job, for `batch` input sets.

    Batch element `q * batch + b` is pixel `pixels[q]` of input set `b` (pixels first, the
    library's layout of sparse patches). `unstable_idx` is `(channel, row, column)` of each
    pixel as the library selects patches; `names` maps the activation and its input node to
    the layer index `j`.
    """

    def __init__(self, plan, pixels, batch, names):
        self.plan, self.batch = plan, batch
        self.pixels = torch.as_tensor(pixels, device=plan.root.patches.patches.device)
        width = plan.shape[2]
        self.unstable_idx = (torch.zeros_like(self.pixels), self.pixels // width,
                             self.pixels % width)
        self.names = dict(names)
        self.generator = None
        self._masks, self._neurons = {}, {}

    @property
    def elements(self):
        """The number of batch elements of the job's problem."""
        return len(self.pixels) * self.batch

    def _layer(self, j):
        """The `LayerPatches` of layer `j`; None is the input."""
        return self.plan.root if j is None else self.plan.layers[j]

    def _patches(self, j):
        """The library's `Patches` of layer `j` at the pixels of the job (their geometry)."""
        return self._layer(j).patches.create_similar(unstable_idx=self.unstable_idx)

    def unfold(self, value, j):
        """`value` `[X, n]` of layer `j` on the patches of the job: `[Q, X, patch]`.

        The library's `maybe_unfold_patches`; zero in the padding.
        """
        layer = self._layer(j)
        rows = value.reshape(1, value.shape[0], *layer.layer).contiguous()
        return maybe_unfold_patches(rows, self._patches(j)).reshape(
            len(self.pixels), value.shape[0], -1)

    def mask(self, j=None):
        """Mask `[Q batch, patch]` of layer `j`: one on a neuron, zero in the padding.

        `j` None is the input.
        """
        if j not in self._masks:
            layer, patches = self._layer(j), self._patches(j)
            valid = create_valid_mask(
                (1, *layer.layer), patches.patches.device, torch.float32,
                patches.patches.shape[-2:], patches.stride, patches.inserted_zeros,
                patches.padding, patches.output_padding, self.unstable_idx)
            # [Q, 1, c, h, w] -> [Q batch, patch]
            self._masks[j] = valid.reshape(len(self.pixels), 1, -1).expand(
                -1, self.batch, -1).reshape(self.elements, -1)
        return self._masks[j]

    def cut(self, value, j, axis=-1):
        """Layer data of layer `j` (None: the input) on the patches, zero in the padding.

        `value` is `[1, batch, ..., n, ...]` (the same for all objectives) with `n` at
        `axis`; returns `[1, Q batch, ..., patch, ...]`.
        """
        if value.shape[0] != 1 or value.shape[1] != self.batch:
            raise ValueError(
                'Layer data cut to patches must be [1, batch, ...]: the same for '
                'all objectives.')
        value = value[0]
        axis = axis % value.ndim
        moved = value.movedim(axis, -1)                        # [batch, ..., n]
        cut = self.unfold(moved.reshape(-1, moved.shape[-1]), j)  # [Q, batch ..., patch]
        cut = cut.reshape(len(self.pixels), *moved.shape[:-1], -1).movedim(-1, axis + 1)
        return cut.reshape(1, self.elements, *cut.shape[2:])

    def cut_d(self, d, j):
        """Ellipsoid axes `[1, batch, K, n]` of layer `j` on the patches.

        Returns `[1, Q batch, K, patch]`. A position in the padding gets the largest axis of its
        patch: a fixed coordinate lies in an ellipsoid with any positive axis.
        """
        cut = self.cut(d, j)
        fill = cut.amax(-1, keepdim=True).expand_as(cut)
        exists = self.mask(j)[None, :, None, :].to(torch.bool).to(cut.device)
        return torch.where(exists, cut, fill)

    def geometry(self, j, like):
        """Size, stride and padding of the patches of layer `j`: `[*like.shape[:2], 8]`.

        Patch height and width, the two strides and the four paddings, in float64. Stored with the
        multipliers; the backward pass checks it against the `Patches` it receives
        (`activation.relax_patches`).
        """
        layer = self.plan.layers[j]
        stride = layer.patches.stride
        stride = (stride, stride) if isinstance(stride, int) else tuple(stride)
        values = torch.tensor([*layer.shape[1:], *stride, *unify_shape(layer.patches.padding)],
                              dtype=torch.float64, device=like.device)
        return values.expand(*like.shape[:2], 8).clone()

    def neurons(self, j):
        """`[Q, patch]`: the neuron of layer `j` at each patch entry, -1 in the padding."""
        if j not in self._neurons:
            size = self._layer(j).size
            numbers = torch.arange(1, size + 1, dtype=torch.float64, device=self.pixels.device)
            self._neurons[j] = self.unfold(numbers[None], j)[:, 0].long() - 1
        return self._neurons[j]

    def restrict(self, state, j):
        """The generator sets of the patches of the job, one per pixel.

        `state` is the `GeneratorState` of the input node of layer `j` for one input set; a
        set keeps the rows of its patch (zero in the padding) and the generators that reach them.
        """
        result = []
        for index in self.neurons(j).to(state.center.device):
            exists = index >= 0
            position = index.clamp(min=0)

            def rows(value):
                if value is None:
                    return None
                value = value[position]
                return value * exists.reshape(-1, *([1] * (value.ndim - 1))).to(value)

            def reaching(matrix):
                # A generator that is zero on the patch does not move it.
                return None if matrix is None else matrix[:, matrix.abs().amax(0) > 0]

            result.append(GeneratorState(
                center=rows(state.center), root=reaching(rows(state.root)),
                box=reaching(rows(state.box)), error=rows(state.error),
                norm=state.norm))
        return result

    def as_neurons(self, states, basis):
        """Results of the job in the layout of the nodes, and their neurons.

        The job holds `[spec, Q batch, ...]` with `spec = 2 c` (`+z` of each channel, then
        `-z`); the nodes hold `[2 c Q, batch, ...]`, row `s Q + q`. `basis`
        (solve.export_basis) is the same for every objective and becomes `[Q, batch, ...]`.
        `neurons` `[c Q]` is the neuron of the start layer of each row of either side.
        """
        pixels = len(self.pixels)

        def layout(value):
            # [spec, Q batch, ...] -> [spec Q, batch, ...]
            return None if value is None else value.reshape(
                value.shape[0] * pixels, self.batch, *value.shape[2:])

        states = {
            name: LayerMultipliers(**{
                field.name: layout(getattr(state, field.name)) for field in fields(state)})
            for name, state in states.items()}

        def per_pixel(value):
            # [spec, Q batch, ...], the same for every objective -> [Q, batch, ...].
            if not torch.equal(value, value[:1].expand_as(value)):
                raise ValueError('Patch constraints must not depend on the objective.')
            return value[0].reshape(pixels, self.batch, *value.shape[2:])

        basis = {name: {field: per_pixel(value) for field, value in record.items()}
                 for name, record in basis.items()}
        channels = torch.arange(self.plan.shape[0], device=self.pixels.device)
        neurons = (channels[:, None] * self.plan.pixels + self.pixels[None, :]).reshape(-1)
        return states, basis, neurons


class PatchGenerator(GeneratorGeometry):
    """The generator sets of the patches of a job: a view of the `GeneratorGeometry` `parent`.

    `get(node)` gives one set per batch element of the job, the set of the node restricted to the
    patch of that pixel, so `enclose` and domain/ellipsoids.py work on patches as on nodes. The
    intervals and the sets on tighter intervals stay with `parent`.
    """

    def __init__(self, parent, job):
        super().__init__(parent.net, parent.bounds, dtype=parent.dtype)
        self.parent, self.job = parent, job
        self.max_columns, self.max_entries = parent.max_columns, parent.max_entries

    @property
    def refreshed(self):
        """The sets on tighter intervals are those of `parent` (not a view)."""
        return self.parent.refreshed

    @refreshed.setter
    def refreshed(self, value):
        # GeneratorGeometry.__init__ sets None before `parent` is there.
        if hasattr(self, 'parent'):
            self.parent.refreshed = value

    def restricted(self, other):
        """The same view of the sets `other` (domain.ellipsoids.refreshed_generator)."""
        return PatchGenerator(other, self.job)

    def get(self, node):
        """The sets of the patches of `node`, one per batch element of the job."""
        if node.name not in self.states:
            states = self.parent.get(node)
            j = self.job.names[node.name]
            if states is None:
                self.states[node.name] = None
            else:
                # [input set][pixel] -> element q * batch + b
                patches = [self.job.restrict(state, j) for state in states]
                self.states[node.name] = [patches[b][q] for q in range(len(self.job.pixels))
                                          for b in range(len(states))]
        return self.states[node.name]


class PatchPlan:
    """The patches of every layer in front of one convolutional layer.

    `depth` is the start layer (whose neurons are bounded) and `shape` its
    `(channels, height, width)`; `layers` holds the `LayerPatches` of layers
    `0 .. depth - 1` and `root` those of the input; `start` is the one-pixel `Patches` at
    the start layer; `links` are the links in front of layers `0 .. depth`.
    """

    def __init__(self, depth, shape, layers, root, start, links):
        self.depth, self.shape = depth, tuple(shape)
        self.layers, self.root, self.start = tuple(layers), root, start
        self.links = tuple(links)

    @property
    def pixels(self):
        """The number of pixels of the start layer."""
        return self.shape[1] * self.shape[2]

    @property
    def saving(self):
        """How many times smaller a patch is than its layer (all layers summed)."""
        layers = (*self.layers, self.root)
        return (sum(layer.size for layer in layers)
                / sum(math.prod(layer.shape) for layer in layers))

    def objectives(self, pixels):
        """Objectives of the neurons of `pixels`: `i` (`+z_i`) and `n + i` (`-z_i`).

        Neurons are in channel, row, column order, as in solve.neuron_objectives.
        """
        width = self.shape[0] * self.pixels
        neurons = [channel * self.pixels + pixel
                   for channel in range(self.shape[0]) for pixel in pixels]
        return neurons + [width + neuron for neuron in neurons]

    def patch_links(self, job):
        """The maps of a job (graph.PatchSegment): patch to patch, and the last one to the pixel.

        Map `j < depth` goes from the patches of layer `j - 1` (the input for `j = 0`) to
        those of layer `j`; map `depth` goes to the pixel of the start layer, all of whose
        channels exist.
        """
        result = []
        for j, link in enumerate(self.links):
            before = self.root if j == 0 else self.layers[j - 1]
            if j == self.depth:
                output_shape, output = (self.shape[0], 1, 1), self.start
            else:
                output_shape, output = self.layers[j].shape, self.layers[j].patches
            result.append(PatchSegment(
                link, before.shape, output_shape, job.batch, output,
                input_mask=job.mask(None if j == 0 else j - 1),
                output_mask=None if j == self.depth else job.mask(j)))
        return result


def _geometry(patches):
    """`patches` without `unstable_idx`: the geometry of the patches, for any rows."""
    return Patches(patches.patches, patches.stride, patches.padding, patches.patches.shape, 0, None,
                   patches.output_shape, patches.inserted_zeros, patches.output_padding,
                   patches.input_shape, patches.padding_pos_masked)


def _uniform(constant, shape):
    """Whether a constant is the same at every pixel of a channel of `shape` `(c, h, w)`."""
    image = _per_output(constant, shape)
    return bool((image == image[:, :1, :1]).all())


def plan_patches(links, depth) -> Optional[PatchPlan]:
    """The patches for the neurons of layer `depth`, or None to bound it on full layers.

    The geometry is the library's: the sparse `Patches` of one neuron of the start layer
    (`BoundedModule.get_sparse_C`) passed back through the links by `bound_backward`. None when
    a link is not a plain convolution (Linear, groups, dilation, a reshape), the layer does not end
    with the convolution, a pointwise constant varies within a channel, or a patch is wider than
    its layer.
    """
    chain = links[:depth + 1]
    for link in chain:
        if (link.dense or any(isinstance(node, RESHAPES) for node in link.nodes)
                or link.layer.groups != 1 or tuple(link.layer.dilation) != (1, 1)):
            return None
        for i, node in enumerate(link.nodes):
            if isinstance(node, POINTWISE) and not _uniform(
                    link.inputs[i][1 - link.positions[i]].forward_value,
                    tuple(node.output_shape[1:])):
                return None
    if not isinstance(chain[-1].nodes[-1], BoundConv):
        return None
    channels, height, width = chain[-1].output_shape
    device = chain[-1].inputs[chain[-1].index][1].forward_value.device
    zero = torch.zeros(1, dtype=torch.long, device=device)
    A = Patches(shape=[1, 1, channels, 1, 1], identity=1, unstable_idx=(zero, zero, zero),
                output_shape=[1, channels, height, width])
    layers = []
    for link in reversed(chain):
        A = per_channel(link)._backward(A)
        if not isinstance(A, Patches):
            return None
        layers.append(LayerPatches(_geometry(A), link.input_shape))
    layers.reverse()
    start = Patches(torch.zeros(1, 1, channels, 1, 1, device=device), 1, 0,
                    [1, 1, channels, 1, 1], output_shape=[1, channels, height, width])
    plan = PatchPlan(depth, (channels, height, width), layers[1:], layers[0], start, chain)
    for layer in (plan.root, *plan.layers):
        patches = layer.patches
        if patches.inserted_zeros or any(unify_shape(patches.output_padding)):
            return None
        # One patch per pixel of the start layer.
        unfolded = inplace_unfold(torch.zeros(1, *layer.layer, device=device),
                                  kernel_size=layer.shape[-2:], stride=patches.stride,
                                  padding=patches.padding)
        if tuple(unfolded.shape[1:3]) != (height, width):
            return None
    return plan


def patch_objectives(net, problem, coefficient, depth, pixels, layers, plan,
                      generator=None):
    """The problem of bounding the neurons of some pixels of a convolutional layer.

    The counterpart of solve.neuron_objectives on patches: `+z` and `-z` of every channel of
    layer `depth` at `pixels` (row-major numbers). `layers` are the layers in front,
    `[1, batch, n, ...]`, on the current intervals. Returns `(problem, coefficient, job)`:
    `2 c` objectives, `Q batch` batch elements, the coefficient `[2 c, Q batch, patch]` and
    the `JobPatches`. With generator sets the ellipsoids of every patch are shrunk to fit
    the set of that patch.
    """
    channels = plan.shape[0]
    batch = coefficient.shape[1]
    names = {}
    for j, layer in enumerate(layers):
        names[layer.name] = names[net[layer.name].inputs[0].name] = j
    job = JobPatches(plan, pixels, batch, names)
    if generator is not None:
        job.generator = PatchGenerator(generator, job)
    links = plan.patch_links(job)
    # Row s: +1 on channel s (s < c), -1 on channel s - c.
    c = coefficient.new_zeros(2 * channels, job.elements, channels)
    rows = torch.arange(2 * channels, device=c.device)
    c[rows, :, rows % channels] = (2 * (rows < channels).to(c) - 1)[:, None]

    prefix = []
    for j, layer in enumerate(layers):
        def cut(value, axis, j=j):
            return None if value is None else job.cut(value, j, axis)

        d = job.cut_d(layer.domain.d, j)
        zhat = cut(layer.domain.zhat, -1)
        if job.generator is not None:
            # Every ellipsoid separately; a patch keeps the cut where no
            # smaller multiple is shown to contain its set.
            scaled = []
            for k in range(d.shape[-2]):
                enclosed, _ = job.generator.enclose(
                    net[layer.name].inputs[0], zhat[0], d[0, :, k, :],
                    preserve_center=True)
                scaled.append(d[0, :, k, :] if enclosed is None else enclosed[1])
            if scaled:
                d = torch.stack(scaled, -2)[None]
        quadratic_bounds = layer.constraints.quadratic_bounds
        quadratic_bounds = type(quadratic_bounds)(**{
            name: cut(value, -2) for name, value in quadratic_bounds._asdict().items()})
        sectors = layer.constraints.sectors
        if sectors is not None:
            sectors = type(sectors)(*(cut(value, -2) for value in sectors))
        prefix.append(replace(
            layer, link=links[j],
            constraints=ActivationConstraints(quadratic_bounds, sectors),
            domain=LayerDomain(zhat, d),
            form=layer.form.on_patch(
                lambda value, j=j: job.cut(value, None if j == 0 else j - 1), links[j])))

    # The input set on the input patch: a ball keeps its radius (the patch of a point of the ball
    # lies in the same ball); a box is cut, with zero width in the padding.
    xhat = job.cut(problem.xhat[None], None)[0]
    rho = problem.rho
    if problem.input_norm == 2:
        if isinstance(rho, Tensor) and rho.numel() > 1:
            # One radius per input set: [batch] -> [Q batch].
            rho = rho.reshape(batch).repeat(len(job.pixels))
    else:
        rho = job.cut(torch.as_tensor(rho).to(xhat)[None], None)[0]
    head = links[depth]
    return (replace(problem, layers=tuple(prefix), xhat=xhat,
                    rho=rho, output_bias=head.bias_contribution(c)),
            head.apply(c), job)
