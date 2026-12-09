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
"""Settings of SDP-CROWN, read once from optimize_bound_args and validated.

Most options are listed in default_optimize_bound_args (optimized_bounds.py); those set by the
verifier are described in complete_verifier/arguments.py. `SDPSettings.domain` derives the layer
settings from the mode and the ellipsoid kind.
"""

from dataclasses import dataclass, field, fields
from typing import Optional

import torch

# The dtype of the tensors of an SDP problem.
DTYPE = torch.float32
MODES = ('ellipsoid', 'affine-image')
ELLIPSOID_KINDS = ('generator', 'lipschitz')
OPTIMIZERS = ('split-pdhg', 'adam')


@dataclass(frozen=True)
class EllipsoidSetSettings:
    """The ellipsoids that the iterations of a fresh call add to each layer (domain/ellipsoids.py).

    `count` is the number `K` of ellipsoids (1: none added). `refresh` and `dual_axes`
    later add ellipsoids on the tightened intervals and shapes from the dual variables,
    `refresh_count` times, each followed by `contraction_steps` steps of the joint radius
    optimization.
    """

    count: int = 1
    refresh: bool = False
    dual_axes: bool = False
    refresh_count: int = 0
    contraction_steps: int = 0


@dataclass(frozen=True)
class DomainSettings:
    """The domain of every layer (domain.layer.DomainBuilder), as the mode decides it.

    `center`: 'generator' (centre of the generator set) or 'image' (`W xhat + b`).
    `input_set`: the input set of the links after the first, 'ball' or 'ellipsoid'.
    `ellipsoids`: the first ellipsoid, 'generator-first' (around the generator centre),
    'generator' (the same shape around the layer centre) or 'ball' (the ball of SDP-CROWN).
    `rebuild`: rebuild the layers on the tightened intervals, else only tighten the intercepts.
    """

    center: str = 'generator'
    input_set: str = 'ball'
    ellipsoids: tuple = ('generator-first',)
    rebuild: bool = False
    ellipsoid_set: EllipsoidSetSettings = field(default_factory=EllipsoidSetSettings)

    @property
    def needs_generator(self):
        """Whether the generator sets of the layers are needed."""
        return (self.center == 'generator' or self.ellipsoid_set.count > 1
                or any(kind.startswith('generator') for kind in self.ellipsoids))


@dataclass(frozen=True)
class FormSettings:
    """The form of every layer (theorem.form.layer_form).

    Mode 'affine-image' puts the `affine_image_layers` (1-based, None: all) in the affine-image
    form and the others in the ellipsoid form; with `intermediate` False only the final objective
    has the affine image, the intermediate bounds are in the ellipsoid form. `perron_iterations`
    0 is `l = 1` in `M` (theorem.gram); with `learn_scale` Adam optimizes `log l` with the
    multipliers.
    """

    mode: str = 'ellipsoid'
    affine_image_layers: Optional[tuple] = None
    perron_iterations: int = 0
    intermediate: bool = True
    learn_scale: bool = False

    def affine_image_at(self, k):
        """Whether layer `k` (0-based) has the affine-image form."""
        if self.mode != 'affine-image':
            return False
        return self.affine_image_layers is None or k + 1 in self.affine_image_layers


@dataclass(frozen=True)
class AdamSettings:
    """Adam on the multipliers (optimize/adam.py), from the `sdp_adam_*` options.

    Learning rates of the directly optimized, the softplus-parametrized and the split (beta)
    multipliers, and their plateau schedule. The loop stops after `early_stop_patience` steps
    without improvement; the recursive mode rebuilds non-ReLU layers every `refresh_interval`
    steps, starts from the CROWN multipliers with `lambda = joint_lambda`, stops when its
    bounds clear the stop criterion by the relative `stop_margin`, and weighs the interval
    widths in its loss by `width_weight` (None: 0 on ReLU networks, 1 otherwise).
    """

    lr: float = 0.01
    lr_softplus: float = 0.3
    lr_beta: float = 0.05
    lr_patience: int = 50
    lr_factor: float = 0.3
    min_lr: float = 1e-6
    early_stop_patience: int = 200
    refresh_interval: int = 100
    joint_lambda: float = 1e-2
    stop_margin: float = 1e-4
    width_weight: Optional[float] = None
    # The SDP-CROWN baseline: g in the form of alpha-CROWN, and no y <= U (theorem/relu.py).
    g_form: str = 'free'
    relu_upper_line: bool = True
    # The learning rate of log lambda per neuron (affine-image form).
    lr_log: float = 0.1
    interval_margin: float = 2e-5
    # The least lambda d^2 of a ReLU neuron while optimizing (d its semi-axis, so the floor is the
    # same on a small and a large set): near 0, phi^2 / (2 lambda) makes every step in g costly.
    min_lambda: float = 1e-3
    # Steps over which a session from multipliers (a BaB child) raises its learning rates linearly.
    child_warmup: int = 10
    # The learning rate of log l of the affine image (learn_scale).
    lr_scale: float = 0.05
    # > 0: the steps see T logsumexp(gamma / T) over the rows of the affine-image term, T = this
    # times the largest row, instead of the largest row alone (the bound keeps the largest row).
    row_smoothing: float = 0.02


@dataclass(frozen=True)
class SplitPDHGSettings:
    """Split-PDHG (optimize/split_pdhg.py), from the `sdp_pdhg_*` options.

    The primal/dual balance before the trial runs choose one, the blocks between Anderson
    accelerations in a continuing call (every block in a fresh call), and the alpha phases:
    alpha-CROWN steps per round for the final objective and for the neuron objectives, and
    their learning rate.
    """

    initial_balance: float = 10.
    acceleration_interval: int = 5
    alpha_steps: int = 20
    endpoint_alpha_steps: int = 10
    alpha_lr: float = .05


def _sub_settings(cls, opts, prefix):
    """`cls` from the options `prefix + field name`; a missing option has its default."""
    return cls(**{f.name: opts.get(prefix + f.name, f.default) for f in fields(cls)})


@dataclass(frozen=True)
class SDPSettings:
    """The settings of a call, from the `sdp_*` options.

    With more than one ellipsoid per layer the added ellipsoids are refreshed
    `ellipsoid_refreshes` times, each followed by `ellipsoid_radius_steps` steps of their
    radius optimization.
    """

    mode: str = 'ellipsoid'
    affine_image_layers: Optional[tuple] = None
    affine_image_intermediate: bool = True
    ellipsoid_kind: str = 'generator'
    ellipsoid_count: int = 1
    perron_iterations: int = 0
    learn_scale: bool = False
    optimizer: str = 'split-pdhg'
    ellipsoid_refreshes: int = 2
    ellipsoid_radius_steps: int = 10
    adam: AdamSettings = field(default_factory=AdamSettings)
    split_pdhg: SplitPDHGSettings = field(default_factory=SplitPDHGSettings)

    def __post_init__(self):
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f'The optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}.')
        if self.mode not in MODES:
            raise ValueError(f"sdp mode must be one of {MODES}, got {self.mode!r}.")
        if self.ellipsoid_kind not in ELLIPSOID_KINDS:
            raise ValueError(f'The ellipsoid kind must be one of {ELLIPSOID_KINDS}, '
                             f'got {self.ellipsoid_kind!r}.')
        if (isinstance(self.ellipsoid_count, bool) or not isinstance(self.ellipsoid_count, int)
                or self.ellipsoid_count < 1):
            raise ValueError('The ellipsoid count must be a positive integer.')
        if self.perron_iterations < 0:
            raise ValueError('The Perron iterations must be nonnegative.')
        if self.learn_scale and (self.optimizer != 'adam' or self.mode != 'affine-image'
                                 or self.perron_iterations):
            raise ValueError('learn_scale needs the affine-image mode, the Adam optimizer and no '
                             'Perron iterations.')

    @property
    def domain(self):
        """The `DomainSettings` that the mode and the kind of ellipsoid decide."""
        generator = self.ellipsoid_kind == 'generator'
        # A ball is around the image of the input centre, as the affine image of any layer.
        image = self.mode == 'affine-image' or not generator
        first = ('generator' if image else 'generator-first') if generator else 'ball'
        added = self.ellipsoid_count > 1
        return DomainSettings(
            center='image' if image else 'generator',
            input_set='ellipsoid' if generator else 'ball',
            ellipsoids=(first,),
            rebuild=image,
            ellipsoid_set=EllipsoidSetSettings(
                count=self.ellipsoid_count, refresh=added, dual_axes=added,
                refresh_count=self.ellipsoid_refreshes if added else 0,
                contraction_steps=self.ellipsoid_radius_steps if added else 0))

    @property
    def form(self):
        """The `FormSettings` of the layers."""
        layers = self.affine_image_layers
        return FormSettings(self.mode, None if layers is None else tuple(layers),
                            self.perron_iterations, self.affine_image_intermediate,
                            self.learn_scale)

    @classmethod
    def from_options(cls, opts):
        """The settings from `optimize_bound_args`; a missing option has its default."""
        return cls(
            mode=opts.get('sdp_mode', cls.mode),
            affine_image_layers=opts.get('sdp_affine_image_layers', cls.affine_image_layers),
            affine_image_intermediate=bool(opts.get('sdp_affine_image_intermediate',
                                                    cls.affine_image_intermediate)),
            ellipsoid_kind=opts.get('sdp_ellipsoid_kind', cls.ellipsoid_kind),
            ellipsoid_count=opts.get('sdp_ellipsoid_count', cls.ellipsoid_count),
            perron_iterations=int(opts.get('sdp_perron_iterations', cls.perron_iterations)),
            learn_scale=bool(opts.get('sdp_learn_scale', cls.learn_scale)),
            optimizer=opts.get('sdp_optimizer', cls.optimizer),
            ellipsoid_refreshes=int(opts.get('sdp_ellipsoid_refreshes', cls.ellipsoid_refreshes)),
            ellipsoid_radius_steps=int(opts.get('sdp_ellipsoid_radius_steps',
                                                cls.ellipsoid_radius_steps)),
            adam=_sub_settings(AdamSettings, opts, 'sdp_adam_'),
            split_pdhg=_sub_settings(SplitPDHGSettings, opts, 'sdp_pdhg_'))
