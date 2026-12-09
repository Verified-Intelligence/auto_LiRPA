"""Properties of ``BoundHardTanh.bound_relax`` on a grid of (l, u) boxes, plus
the alpha state contract of ``bound_backward``.

The grid checks are exact rather than sampled: hardtanh and its relaxation are
both piecewise linear, so the extremes of ``U - f`` and ``f - L`` are attained at
one of l, u, min_val, max_val, and so is the least-area enclosing line.
"""

import pytest
import torch
import torch.nn as nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.bound_ops import BoundConstant, BoundHardTanh
from auto_LiRPA.linear_bound import LinearBound
from auto_LiRPA.perturbations import PerturbationLpNorm

# Symmetric, narrow, strictly positive, and asymmetric clip ranges.
CLIP_RANGES = [(-1.0, 1.0), (-0.25, 0.25), (1.0, 10.0), (-5.0, 2.0)]
OPTIONS = ['same-slope', 'adaptive']

# Grid resolution, giving 4753 boxes per clip range.
GRID_N = 96

# float64 throughout, so a violation this small is rounding.
TOL = 1e-9


def _node(option, x, min_val, max_val):
    """A BoundHardTanh whose graph inputs carry the clip bounds.

    bound_relax reads them off `self.inputs`, the way the real graph supplies
    them.
    """
    dtype = x.lower.dtype
    mn = BoundConstant(attr={'value': torch.tensor(min_val, dtype=dtype)})
    mx = BoundConstant(attr={'value': torch.tensor(max_val, dtype=dtype)})
    return BoundHardTanh(inputs=[x, mn, mx],
                         options={'same_slope': option == 'same-slope'})


def _relax(option, lower, upper, min_val, max_val):
    """Call bound_relax directly and return its four coefficients."""
    x = LinearBound(lower=lower, upper=upper)
    node = _node(option, x, min_val, max_val)
    node.bound_relax(x, init=True)
    return node.lw, node.lb, node.uw, node.ub


def _boxes(min_val, max_val, n=GRID_N):
    """Every (l, u) with l < u from a grid reaching well past the clip band.

    min_val and max_val are added explicitly so the region boundaries are hit
    exactly.
    """
    span = max_val - min_val
    points = torch.linspace(min_val - 2 * span, max_val + 2 * span, n,
                            dtype=torch.float64)
    kinks = torch.tensor([min_val, max_val], dtype=torch.float64)
    points = torch.cat([points, kinks]).unique()
    i, j = torch.triu_indices(len(points), len(points), offset=1)
    return points[i], points[j]


def _violation(lower, upper, min_val, max_val, lw, lb, uw, ub):
    """Per box, how far L rises above hardtanh and how far U falls below it.

    Both are zero for a sound relaxation.
    """
    zero = torch.zeros_like(lower)
    below, above = zero.clone(), zero.clone()
    for x in (lower, upper, torch.full_like(lower, min_val),
              torch.full_like(lower, max_val)):
        inside = (x >= lower) & (x <= upper)
        fx = x.clamp(min=min_val, max=max_val)
        below = torch.maximum(
            below, torch.where(inside, (lw * x + lb) - fx, zero))
        above = torch.maximum(
            above, torch.where(inside, fx - (uw * x + ub), zero))
    return below, above


@pytest.mark.parametrize('option', OPTIONS)
@pytest.mark.parametrize('min_val,max_val', CLIP_RANGES)
def test_relaxation_encloses_hardtanh(option, min_val, max_val):
    lower, upper = _boxes(min_val, max_val)
    below, above = _violation(lower, upper, min_val, max_val,
                              *_relax(option, lower, upper, min_val, max_val))
    for name, viol in (('lower line rises above', below),
                       ('upper line falls below', above)):
        worst = int(viol.argmax())
        assert viol[worst] <= TOL, (
            f'{option} on [{min_val:g}, {max_val:g}]: {name} hardtanh by '
            f'{viol[worst]:.3e} on the box [{lower[worst]:g}, {upper[worst]:g}]')


@pytest.mark.parametrize('min_val,max_val', CLIP_RANGES)
def test_same_slope_gives_both_lines_one_slope(min_val, max_val):
    """The option names the property: the two lines have to be parallel."""
    lower, upper = _boxes(min_val, max_val)
    lw, _, uw, _ = _relax('same-slope', lower, upper, min_val, max_val)
    diff = (lw - uw).abs()
    worst = int(diff.argmax())
    assert diff[worst] <= TOL, (
        f'on [{min_val:g}, {max_val:g}] the two lines differ in slope by '
        f'{diff[worst]:.3e} on the box [{lower[worst]:g}, {upper[worst]:g}]')


def test_same_slope_optimization_uses_fixed_bounds():
    """A shared-slope solve keeps HardTanh fixed, including on input reuse."""
    center = torch.zeros(1, 1, dtype=torch.float64)
    bounded_model = BoundedModule(
        nn.Hardtanh(), center,
        bound_opts={'same_slope': True,
                    'optimize_bound_args': {'iteration': 2}},
        device='cpu')
    lower, upper = center - 2.0, center + 2.0
    bounded_input = BoundedTensor(
        center, PerturbationLpNorm(x_L=lower, x_U=upper))

    optimized = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN-Optimized')
    reused = bounded_model.compute_bounds(method='CROWN-Optimized')
    fixed = bounded_model.compute_bounds(x=(bounded_input,), method='CROWN')
    bounded_model.set_bound_opts({'same_slope': False})
    bounded_model.compute_bounds(x=(bounded_input,), method='CROWN-Optimized')
    bounded_model.compute_bounds(method='CROWN', reuse_alpha=True)
    bounded_model.set_bound_opts({'same_slope': True})
    from_adaptive = bounded_model.compute_bounds(method='CROWN', reuse_alpha=True)
    for bounds in (optimized, reused, from_adaptive):
        torch.testing.assert_close(bounds[0], fixed[0])
        torch.testing.assert_close(bounds[1], fixed[1])


@pytest.mark.parametrize('option', OPTIONS)
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32, torch.float64])
def test_exact_and_adjacent_boxes_are_finite_and_sound(option, dtype):
    """Exact and representably narrow boxes retain finite relaxations."""
    exact = torch.tensor([-2.0, -1.0, -0.5, 0.0, 1.0, 2.0], dtype=dtype)
    narrow_lower = torch.tensor([0.5], dtype=dtype)
    narrow_upper = torch.nextafter(
        narrow_lower, torch.full_like(narrow_lower, torch.inf))
    lower = torch.cat([exact, narrow_lower])
    upper = torch.cat([exact, narrow_upper])

    coefficients = _relax(option, lower, upper, -1.0, 1.0)
    assert all(torch.isfinite(value).all() for value in coefficients)
    below, above = _violation(
        lower, upper, -1.0, 1.0, *coefficients)
    tolerance = 4 * torch.finfo(dtype).eps
    assert below.max() <= tolerance
    assert above.max() <= tolerance


@pytest.mark.parametrize('option', OPTIONS)
def test_saturated_and_linear_boxes_stay_exact(option):
    """The three regions where f is linear over the box, in one batch.

    Neither line is free there, so both should land on f itself rather than
    pick up anything from the free branches sharing the batch.
    """
    min_val, max_val = -1.0, 1.0
    #            sat.low  sat.high  linear   both     min      max
    lower = torch.tensor([-3.0,   2.0,   -0.5,   -2.0,   -2.0,   -0.5],
                         dtype=torch.float64)
    upper = torch.tensor([-2.0,   3.0,    0.5,    2.0,    0.5,    2.0],
                         dtype=torch.float64)
    lw, lb, uw, ub = _relax(option, lower, upper, min_val, max_val)

    exact = torch.tensor([min_val, max_val, 0.0], dtype=torch.float64)
    slope = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    for name, w, b in (('lower', lw, lb), ('upper', uw, ub)):
        torch.testing.assert_close(
            w[:3], slope,
            msg=f'{option}: {name} slope leaked into an exact region')
        torch.testing.assert_close(
            b[:3], exact,
            msg=f'{option}: {name} bias leaked into an exact region')

    below, above = _violation(lower, upper, min_val, max_val, lw, lb, uw, ub)
    assert below.max() <= TOL and above.max() <= TOL, (
        f'{option}: mixing the six kinds of box in one batch broke the enclosure')


def _optimal_line(lower, upper, min_val, max_val, upper_side):
    """Least-area enclosing line a*x + b, by exact search.

    The area is convex piecewise linear in the slope, with its minimum at a
    secant through two of l, min_val, max_val, u, so enumerating those secants
    is exact. A kink outside the box clamps onto l or u, which is already a
    candidate, so boxes reaching neither kink need no special case.
    """
    pts = [lower,
           torch.full_like(lower, min_val).clamp(min=lower, max=upper),
           torch.full_like(lower, max_val).clamp(min=lower, max=upper),
           upper]
    vals = [p.clamp(min=min_val, max=max_val) for p in pts]
    mid = (lower + upper) / 2

    slopes = [torch.ones_like(lower)]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            gap = pts[i] - pts[j]
            # Coincident points contribute no crossing; 0 is already a candidate.
            apart = gap.abs() > 0
            slopes.append(torch.where(
                apart,
                (vals[i] - vals[j]) / torch.where(apart, gap,
                                                  torch.ones_like(gap)),
                torch.zeros_like(gap)))

    best = None
    for a in slopes:
        lines = torch.stack([v + a * (mid - p) for p, v in zip(pts, vals)])
        area = lines.max(0).values if upper_side else lines.min(0).values
        if best is None:
            best = area
        else:
            best = torch.minimum(best, area) if upper_side else torch.maximum(best, area)
    return best


@pytest.mark.parametrize('min_val,max_val', CLIP_RANGES)
def test_adaptive_is_area_optimal(min_val, max_val):
    """Adaptive lines minimize relaxation area over each input box."""
    lower, upper = _boxes(min_val, max_val)
    both_free = (lower < min_val) & (upper > max_val)
    assert both_free.sum() > 100, 'the grid reached too few two-sided boxes'
    lw, lb, uw, ub = _relax('adaptive', lower, upper, min_val, max_val)
    mid = (lower + upper) / 2

    excess_upper = (uw * mid + ub) - _optimal_line(
        lower, upper, min_val, max_val, upper_side=True)
    excess_lower = _optimal_line(
        lower, upper, min_val, max_val, upper_side=False) - (lw * mid + lb)
    for name, excess in (('upper', excess_upper), ('lower', excess_lower)):
        worst = int(excess.argmax())
        assert excess[worst] <= TOL, (
            f'on [{min_val:g}, {max_val:g}] the {name} line encloses '
            f'{excess[worst]:.3e} more area than the optimum, on the box '
            f'[{lower[worst]:g}, {upper[worst]:g}]')


class _StartNode:
    """The generic backward path only reads `.name` off the start node."""
    name = 'start'


def test_initialized_alpha_reproduces_fixed_relaxation():
    """The alpha seed represents the complete fixed adaptive relaxation."""
    lower = torch.tensor(
        [[-3.0, 2.0, -0.5], [-2.0, -2.0, -0.5]], dtype=torch.float64)
    upper = torch.tensor(
        [[-2.0, 3.0, 0.5], [2.0, 0.5, 2.0]], dtype=torch.float64)
    x = LinearBound(lower=lower, upper=upper)
    node = _node('adaptive', x, -1.0, 1.0)
    node.bound_relax(x)
    fixed = tuple(
        value.clone() for value in (node.lw, node.lb, node.uw, node.ub))

    spec = 3
    node.init_opt_parameters([(_StartNode.name, spec)])
    node.opt_reuse()
    node._start = _StartNode.name
    node.bound_relax(x)

    for optimized, expected in zip(
            (node.lw, node.lb, node.uw, node.ub), fixed):
        torch.testing.assert_close(
            optimized, expected[None, None].expand_as(optimized))


def _alpha(lo, hi, spec, shape):
    """Ratios spanning [lo, hi], one per slot, spec, batch element and neuron.

    The slot axis varies fastest, so every slot reaches both ends of the range.
    """
    values = torch.linspace(lo, hi, 4 * spec * shape.numel(),
                            dtype=torch.float64)
    return values.reshape(spec, *shape, 4).movedim(-1, 0)


def test_reused_alpha_controls_relaxation_without_start_shape():
    """Reused alpha supplies spec and batch dimensions without start_shape."""
    min_val, max_val = -1.0, 1.0
    # Two batch elements crossing both thresholds, with different boxes, so a
    # relaxation taken from batch element 0 would show up.
    lower = torch.tensor([[-2.0, -3.0], [-4.0, -1.5]], dtype=torch.float64)
    upper = torch.tensor([[2.0, 4.0], [1.5, 3.0]], dtype=torch.float64)
    x = LinearBound(lower=lower, upper=upper)
    node = _node('adaptive', x, min_val, max_val)
    node.batch_dim = 0
    node.opt_reuse()
    spec = 3
    # Values vary across every semantic axis used by the relaxation.
    ratio_range = (-0.75, 1.75)
    alpha = _alpha(*ratio_range, spec, lower.shape)
    node.alpha[_StartNode.name] = alpha
    ratio = alpha.clamp(0., 1.)

    last_A = torch.ones(spec, *lower.shape, dtype=torch.float64)
    As, lbias, ubias = node.bound_backward(
        last_A, last_A.clone(), x, *node.inputs[1:],
        start_node=_StartNode(), reduce_bias=False)
    lA, uA = As[0]

    assert As[1] == (None, None) and As[2] == (None, None)
    assert lA.shape == last_A.shape and uA.shape == last_A.shape

    # On a box crossing both thresholds the free slope is
    # ratio * (max_val - min_val) / (upper - min_val) below, and
    # ratio * (max_val - min_val) / (max_val - lower) above. With an
    # all-positive last_A the returned A is that slope. Slot 0 is the lower
    # line's lA pass, slot 3 the upper line's uA pass.
    diff = max_val - min_val
    torch.testing.assert_close(lA, ratio[0] * diff / (upper - min_val),
                               rtol=1e-6, atol=0)
    torch.testing.assert_close(uA, ratio[3] * diff / (max_val - lower),
                               rtol=1e-6, atol=0)
    assert lbias.shape == last_A.shape
    assert ubias.shape == last_A.shape
    torch.testing.assert_close(lbias, min_val * (1. - lA))
    torch.testing.assert_close(ubias, max_val * (1. - uA))
    # The batch elements must not share a relaxation.
    assert not torch.allclose(lA[:, 0], lA[:, 1])

    # Whatever ratios came back, the two lines still have to enclose hardtanh.
    below, above = _violation(lower, upper, min_val, max_val,
                              node.lw, node.lb, node.uw, node.ub)
    assert below.max() < TOL and above.max() < TOL, (
        f'ratios in {ratio_range} break the enclosure by '
        f'({below.max():.3g}, {above.max():.3g})')
