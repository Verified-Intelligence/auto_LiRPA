Bound Options
====================

Bound options can be set by passing a dictionary to the `bound_opts` argument for `BoundedModule`.
This page lists available bound options.

## Arguments for Optimizing Bounds (`optimize_bound_args`)

Arguments for optimizing bounds with the `CROWN-Optimized` method can be provided as a dictionary. `dynamic-forward-optimized` uses the same iteration, optimizer, learning-rate, and stopping settings, and imposes the relaxation-specific settings described in the [shared affine relaxation example](examples.md#optimizing-and-reading-a-shared-affine-relaxation). Available arguments include:

* `enable_alpha_crown` (bool, default `True`): Enable α-CROWN (optimized CROWN/LiRPA).

* `enable_beta_crown` (bool, default `False`): Enable β-CROWN.

* `optimizer` (str, default `adam`): Optimizer: `adam` or `sgd`.

* `lr_alpha` (float, default 0.5), `lr_beta` (default 0.05): Learning rates for α and β parameters in α-CROWN and β-CROWN.

* `lr_decay` (float, default 0.98): Learning rate decay factor for the `ExponentialLR` scheduler.

* `iteration` (int, default 20): Number of optimization iterations.

* `loss_reduction_func` (function): Function for loss reduction over the specification dimension. By default, `auto_LiRPA.utils.reduction_sum` sums each batch element's specification bounds.

* `stop_criterion_func` (function): Early-stop criterion returning a boolean tensor of shape `(batch_size, 1)`, or a scalar boolean. The default returns `False`. Helpers include `auto_LiRPA.utils.stop_criterion_min`, `stop_criterion_max`, and `stop_criterion_all`. For example, `stop_criterion_min(threshold)` marks a batch element complete when its minimum specification bound exceeds the threshold.

* `keep_best` (bool, default `True`): If `True`, save α, β and bounds at the best iteration. Otherwise the last iteration result is used.

* `use_shared_alpha` (bool or `'network'`, default `False`): If `True`, each neuron's α is shared across specifications for the same backward start node and bound side, saving memory at the cost of flexibility. With `'network'`, each ReLU neuron has one α shared across specifications, backward start nodes, and lower and upper bounds. This mode supports ReLU only. Together with `same_slope=True`, it defines one affine relaxation of the network, which can be read by either forward or backward propagation.

* `reproduce_alpha_bounds` (bool, default `False`): Save bounds and α from one best iteration, selected by `loss_reduction_func`, so replaying those α reproduces the returned bounds. With shared α and multiple specifications, enable this option to avoid combining bounds from different iterations.

* `fix_interm_bounds` (bool, default `True`): Optimize final bounds with fixed intermediate bounds during alpha/beta CROWN.

* `init_alpha` (bool, default `True`): Initial alpha variables by calling CROWN once.

* `early_stop_patience` (int, default, 10): Number of iterations that we will start considering early stop if tracking no improvement.

* `start_save_best` (float, default 0.5): Start to save optimized best bounds when current_iteration > int(iteration*start_save_best)


## ReLU lower-bound initialization

`relu.lower_bound_init` selects the initial lower-bound relaxation for unstable
ReLU activations (see the
[CROWN paper](https://arxiv.org/pdf/1811.00866.pdf)). Pass it through the
operator-specific options, for example
`bound_opts={'relu': {'lower_bound_init': 'zero-lb'}}`:

* `adaptive` (default): For unstable neurons, use lower slope 1 when the upper
  slope is greater than 0.5, and lower slope 0 otherwise. This is CROWN-Ada in
  the original CROWN paper.

* `zero-lb`: Always use 0 as the slope of lower bound for unstable neurons.

* `one-lb`: Always use 1 as the slope of lower bound for unstable neurons.

## Same-slope relaxations

`same_slope` is a top-level boolean option, defaulting to `False`. Setting it
to `True` pairs the local lower and upper slopes for every supported nonlinear
relaxation and takes precedence over `relu.lower_bound_init`.

| Operator | CROWN | Forward | Alpha-CROWN |
| --- | --- | --- | --- |
| ReLU | Shared slopes | Shared slopes | Optimizes shared slopes |
| Tanh, sigmoid, arctan, tangent on a pole-free interval, positive scalar odd-integer powers | Fixed shared slopes | Fixed shared slopes | Keeps the fixed shared slopes |
| Sine, cosine | Fixed shared slopes | Fixed shared slopes | Keeps the fixed shared slopes |
| HardTanh | Fixed shared slopes | Unsupported | Keeps the fixed shared slopes |

Other perturbed nonlinear relaxations raise an operator-capability error before
affine propagation, including when intermediate bounds are supplied. Affine
and structural operators use their ordinary propagation. In mixed graphs,
alpha-CROWN optimizes ReLU while retaining the other fixed shared-slope bounds.

When no alpha activation is enabled and beta/output-constraint optimization is
off, `alpha-CROWN` uses ordinary CROWN bounds and `forward-optimized` uses
ordinary forward bounds. The corresponding ordinary CROWN query rules apply
to `return_A` in this backward fallback; `forward-optimized` retains its
restriction against `return_A`.

The constraint pairs the local lower and upper slopes within each
propagation direction. Ordinary alpha-CROWN can use different parameters for
different queries, start nodes, and bound sides. With
`use_shared_alpha='network'`, each ReLU neuron instead uses one parameter
across those dimensions. `dynamic-forward-optimized` sets both options for
its scoped search, so forward and reverse extraction read the same affine
relaxation.

### Configuration migration

Replace `activation_bound_option='same-slope'` with
`bound_opts={'same_slope': True}`. For `adaptive`, `zero-lb`, or `one-lb`, pass
the selected value through `relu.lower_bound_init`, for example:

```python
bound_opts = {
    'same_slope': False,
    'relu': {'lower_bound_init': 'zero-lb'},
}
```

The verifier exposes the constraint as `solver.crown.same_slope` in YAML and
`--same_slope` on the command line.

## Other Options

* `dynamic_forward` (dict): Dynamic-forward generator extraction options. `generators` selects `'auto'` (default), `'forward'`, or `'reverse'`. Reverse extraction supports one input box. `dynamic-forward-optimized` searches one input box using `optimize_bound_args`, including `iteration`, `lr_alpha`, `lr_decay`, and stopping criteria. It maximizes the worst lower bound using one shared same-slope ReLU relaxation and fixed intermediate bounds. Upper bounds use those same slopes. Alpha and beta parameters already on the module are preserved. Gradients of the result hold the selected slopes and intermediate bounds fixed; input-box and model gradients remain available. Search excludes beta, cuts, output-constraint refinement, and mixed-precision optimization. See the [shared affine relaxation example](examples.md#optimizing-and-reading-a-shared-affine-relaxation) for the API, supported scope, and a runnable CPU example.

* `loss_fusion`: If `True`, this bounded module has loss fusion, i.e., the loss function is also included in the module and the output of the model is the loss rather than logits.

* `deterministic`: If `True`, make PyTorch use deterministic algorithms.

* `clampmult_patches_padding_pos_masked` (bool, default `False`): If `True`, mark `Patches` returned by clamp multiplication as having padding positions already masked. ReLU's ordinary backward relaxation establishes this guarantee independently: its unfolded slopes are zero on padding cells. Cut-dependent ReLU propagation retains its own masking logic.

* `matmul`: If set to `economic`, use a memory-efficient IBP implementation for relaxing the `matmul` operation when both arguments of `matmul` are perturbed, which does not expand all the elementary multiplications to save memory.
