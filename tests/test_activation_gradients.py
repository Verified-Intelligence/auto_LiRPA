"""Tests for bounds on activation gradients in Jacobian graphs."""
import pytest
import torch
import torch.nn as nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.jacobian import JacobianOP
from auto_LiRPA.linear_bound import LinearBound
from auto_LiRPA.operators.base import OperatorCapabilityError
from auto_LiRPA.operators.s_shaped import (
    BoundSigmoidGrad, BoundTanhGrad, SigmoidGradOp, TanhGradOp,
)
from auto_LiRPA.perturbations import PerturbationLpNorm


class JacobianModel(nn.Module):
    """Compute the Jacobian of one elementwise activation."""

    def __init__(self, activation):
        super().__init__()
        self.activation = activation

    def forward(self, x):
        return JacobianOP.apply(self.activation(x), x)


class MixedJacobianModel(nn.Module):
    """Combine activation Jacobians whose inputs have different dtypes."""

    def forward(self, x_float, x_double):
        tanh_jacobian = JacobianOP.apply(torch.tanh(x_float), x_float)
        sigmoid_jacobian = JacobianOP.apply(
            torch.sigmoid(x_double), x_double)
        return tanh_jacobian.to(torch.float64) + sigmoid_jacobian


class NegatedGradientModel(nn.Module):
    """Apply a negative upstream coefficient to an activation gradient."""

    def __init__(self, gradient):
        super().__init__()
        self.gradient = gradient

    def forward(self, x):
        return -self.gradient(x)


class TiltedGradientModel(nn.Module):
    """Tilt each gradient by a linear term and return both output signs."""

    def __init__(self, gradient, linear_coeffs):
        super().__init__()
        self.gradient = gradient
        self.register_buffer('linear_coeffs', linear_coeffs)

    def forward(self, x):
        value = self.gradient(x) + self.linear_coeffs * x
        return torch.cat((value, -value), dim=1)


def _tanh_gradient(x):
    return 1 - torch.tanh(x).square()


def _sigmoid_gradient(x):
    sigmoid_x = torch.sigmoid(x)
    return sigmoid_x * (1 - sigmoid_x)


def _gradient_extrema(function, lower, upper):
    """Return exact extrema of a bell-shaped gradient on each interval."""
    endpoint_values = torch.stack((function(lower), function(upper)))
    exact_lower = endpoint_values.amin(dim=0)
    endpoint_upper = endpoint_values.amax(dim=0)
    contains_zero = torch.logical_and(lower <= 0, upper >= 0)
    exact_upper = torch.where(
        contains_zero, function(torch.zeros_like(lower)), endpoint_upper)
    return exact_lower, exact_upper


def _bounded_inputs(values, lowers, uppers):
    return tuple(
        BoundedTensor(
            value,
            PerturbationLpNorm(x_L=lower, x_U=upper),
        )
        for value, lower, upper in zip(values, lowers, uppers)
    )


def _compute_with_default_dtype(
        model, values, lowers, uppers, method, default_dtype):
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        bounded_model = BoundedModule(model, values)
        return bounded_model.compute_bounds(
            x=_bounded_inputs(values, lowers, uppers), method=method)
    finally:
        torch.set_default_dtype(previous_dtype)


def _assert_default_independent_and_sound(
        model, values, lowers, uppers, method, exact_lower, exact_upper):
    results = [
        _compute_with_default_dtype(
            model, values, lowers, uppers, method, default_dtype)
        for default_dtype in (torch.float32, torch.float64)
    ]
    for actual, expected in zip(results[0], results[1]):
        assert torch.equal(actual, expected)

    lower, upper = results[0]
    exact_lower = exact_lower.reshape_as(lower)
    exact_upper = exact_upper.reshape_as(upper)
    tolerance = 1e-5 if lower.dtype == torch.float32 else 1e-12
    assert torch.all(lower <= exact_lower + tolerance)
    assert torch.all(upper >= exact_upper - tolerance)
    return lower, upper


ACTIVATIONS = (
    pytest.param(torch.tanh, _tanh_gradient, id='tanh'),
    pytest.param(torch.sigmoid, _sigmoid_gradient, id='sigmoid'),
)


@pytest.fixture(params=(
    pytest.param((
        BoundTanhGrad, TanhGradOp.apply,
        ((0.291644018195216, 499.0750719966653),
         (0.25877195167436084, 495.66558264917336))), id='tanh'),
    pytest.param((
        BoundSigmoidGrad, SigmoidGradOp.apply,
        ((0.4298720964242801, 58.48134198714478),
         (1.22440134671744, 413.64038253919693))), id='sigmoid'),
))
def bell_gradient_case(request):
    """Return the operator, exported gradient, and two in-table crossing boxes."""
    return request.param


@pytest.mark.parametrize('activation,gradient', ACTIVATIONS)
@pytest.mark.parametrize('method', ('CROWN', 'forward'))
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_activation_jacobian_bounds_ignore_default_dtype(
        activation, gradient, method, dtype):
    lower = torch.tensor([[-2.0, -0.3, 0.2]], dtype=dtype)
    upper = torch.tensor([[-0.4, 0.6, 2.5]], dtype=dtype)
    center = (lower + upper) / 2
    gradient_lower, gradient_upper = _gradient_extrema(
        gradient, lower, upper)
    exact_lower = torch.diag_embed(gradient_lower)
    exact_upper = torch.diag_embed(gradient_upper)

    actual_lower, actual_upper = _assert_default_independent_and_sound(
        JacobianModel(activation), (center,), (lower,), (upper,), method,
        exact_lower, exact_upper)

    assert actual_lower.dtype == dtype
    assert actual_upper.dtype == dtype


def test_mixed_dtype_activation_jacobians_are_node_owned():
    lowers = (
        torch.tensor([[0.0, -0.3]], dtype=torch.float32),
        torch.tensor([[0.1, -0.2]], dtype=torch.float64),
    )
    uppers = (
        torch.tensor([[0.2, -0.1]], dtype=torch.float32),
        torch.tensor([[0.3, 0.0]], dtype=torch.float64),
    )
    centers = tuple(
        (lower + upper) / 2 for lower, upper in zip(lowers, uppers))
    tanh_lower, tanh_upper = _gradient_extrema(
        _tanh_gradient, lowers[0], uppers[0])
    sigmoid_lower, sigmoid_upper = _gradient_extrema(
        _sigmoid_gradient, lowers[1], uppers[1])
    exact_lower = torch.diag_embed(tanh_lower.to(torch.float64)
                                   + sigmoid_lower)
    exact_upper = torch.diag_embed(tanh_upper.to(torch.float64)
                                   + sigmoid_upper)

    actual_lower, actual_upper = _assert_default_independent_and_sound(
        MixedJacobianModel(), centers, lowers, uppers, 'CROWN',
        exact_lower, exact_upper)

    assert actual_lower.dtype == torch.float64
    assert actual_upper.dtype == torch.float64


@pytest.mark.parametrize(
    'gradient,exact_gradient,lower_value,upper_value',
    (
        # The upper endpoint is inside the central region; lookup selects the
        # grid cell immediately below Tanh's negative inflection point.
        pytest.param(
            TanhGradOp.apply, _tanh_gradient,
            -0.744972619858304, -0.6558182477951053,
            id='tanh-negative-inflection'),
        # Sigmoid's negative inflection point has the same lookup boundary.
        pytest.param(
            SigmoidGradOp.apply, _sigmoid_gradient,
            -1.403, -1.314, id='sigmoid-negative-inflection'),
    ),
)
def test_gradient_bounds_are_sound_near_negative_inflection(
        gradient, exact_gradient, lower_value, upper_value):
    """A negative upstream coefficient must not expose an invalid tangent."""
    lower = torch.tensor([[lower_value]], dtype=torch.float64)
    upper = torch.tensor([[upper_value]], dtype=torch.float64)
    center = (lower + upper) / 2
    bounded_model = BoundedModule(
        NegatedGradientModel(gradient), center)
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(norm=float('inf'), x_L=lower, x_U=upper),
    )

    actual_lower, actual_upper = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN')
    exact_lower, exact_upper = _gradient_extrema(
        exact_gradient, lower, upper)
    expected_lower = -exact_upper
    expected_upper = -exact_lower
    tolerance = 1e-12

    assert torch.all(actual_lower <= expected_lower + tolerance)
    assert torch.all(actual_upper >= expected_upper - tolerance)


@pytest.mark.parametrize('method', ('CROWN', 'forward'))
def test_gradient_relaxation_covers_all_interval_regions(method):
    """Central, one-sided, and crossing intervals are all classified."""
    # Central, right, left, right-crossing, left-crossing, and wide-crossing.
    lower = torch.tensor([[-0.4, 0.7, -1.0, -1.0, -1.0, -2.0]])
    upper = torch.tensor([[0.4, 1.0, -0.7, 1.0, 0.4, 2.0]])
    center = (lower + upper) / 2
    bounded_model = BoundedModule(
        NegatedGradientModel(TanhGradOp.apply), center)
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(norm=float('inf'), x_L=lower, x_U=upper),
    )

    actual_lower, actual_upper = bounded_model.compute_bounds(
        x=(bounded_input,), method=method)
    exact_lower, exact_upper = _gradient_extrema(
        _tanh_gradient, lower, upper)

    assert torch.all(actual_lower <= -exact_upper + 1e-5)
    assert torch.all(actual_upper >= -exact_lower - 1e-5)


@pytest.mark.parametrize('operator_cls', (BoundTanhGrad, BoundSigmoidGrad))
def test_gradient_relaxation_regions_form_a_partition(operator_cls):
    """Every interval, including inflection boundaries, has one region."""
    bound_operator = operator_cls()
    inflection = bound_operator.inflection_point
    # Breakpoints, tails, and interior points generate every interval geometry.
    points = inflection * torch.tensor(
        [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
        dtype=torch.float64)
    lower, upper = torch.meshgrid(points, points, indexing='ij')
    valid = lower <= upper
    lower, upper = lower[valid], upper[valid]

    regions = torch.stack(
        bound_operator._relaxation_region_masks(lower, upper))

    assert torch.equal(
        regions.sum(dim=0), torch.ones_like(lower, dtype=torch.int64))
    assert torch.all(regions.flatten(1).any(dim=1))
    at_inflection = (lower == upper) & (lower.abs() == inflection)
    assert torch.all(regions[0, at_inflection])


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_bell_gradient_upper_lines_cover_interval(bell_gradient_case, dtype):
    """Upper lines cover endpoints and interior points in both crossing directions."""
    operator_cls, gradient, boxes = bell_gradient_case
    node = operator_cls()
    inflection = node.inflection_point
    # Regression boxes, an ordinary crossing, the central region, a convex
    # tail, and degenerate/nearby intervals at the curvature boundary and zero.
    positive_boxes = (*boxes, (-0.5 * inflection, 2 * inflection),
                      (-0.5 * inflection, 0.5 * inflection),
                      (2 * inflection, 3 * inflection),
                      (inflection, inflection),
                      (inflection - 1e-4, inflection + 1e-4), (0., 0.),
                      (0.25, 500.))
    endpoints = torch.tensor(positive_boxes, dtype=dtype)
    lower, upper = endpoints[:, 0], endpoints[:, 1]
    lower, upper = torch.stack((lower, -upper)), torch.stack((upper, -lower))
    node.bound_relax(LinearBound(lower=lower, upper=upper), init=True)

    fraction = torch.linspace(0., 1., 257, dtype=dtype).view(-1, 1, 1)
    samples = (1 - fraction) * lower + fraction * upper
    # Include curvature boundaries and the peak when they lie in each box.
    critical = lower.new_tensor([-inflection, 0., inflection]).view(-1, 1, 1)
    critical = torch.clamp(critical, min=lower, max=upper)
    samples = torch.cat((samples, critical))
    line = node.uw * samples + node.ub
    tolerance = 2e-6 if dtype == torch.float32 else 1e-12
    assert torch.isfinite(node.uw).all()
    assert torch.isfinite(node.ub).all()
    assert torch.all(line >= gradient(samples) - tolerance)


@pytest.mark.parametrize('method', ('IBP', 'forward', 'CROWN'))
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_tilted_bell_gradient_bounds_and_reused_inputs(
        bell_gradient_case, method, dtype):
    """Composed bounds contain exact ranges with positive and negative upstream A."""
    _, gradient, boxes = bell_gradient_case
    endpoints = torch.tensor(boxes, dtype=dtype)
    positive_lower, positive_upper = endpoints[:, 0], endpoints[:, 1]
    lower = torch.cat((positive_lower, -positive_upper)).unsqueeze(0)
    upper = torch.cat((positive_upper, -positive_lower)).unsqueeze(0)
    linear_coeffs = lower.new_tensor([[1., 1., -1., -1.]])
    model = TiltedGradientModel(gradient, linear_coeffs)
    center = (lower + upper) / 2
    bounded_model = BoundedModule(model, center, device='cpu')
    bounded_input = BoundedTensor(
        center, PerturbationLpNorm(x_L=lower, x_U=upper))

    # The derivatives of both bell functions have magnitude below one, so
    # adding +/-x fixes monotonicity and gives exact endpoint extrema.
    value_l = gradient(lower) + linear_coeffs * lower
    value_u = gradient(upper) + linear_coeffs * upper
    exact_min = torch.minimum(value_l, value_u)
    exact_max = torch.maximum(value_l, value_u)
    exact_lower = torch.cat((exact_min, -exact_max), dim=1)
    exact_upper = torch.cat((exact_max, -exact_min), dim=1)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10
    for query_input in ((bounded_input,), None):
        actual_lower, actual_upper = bounded_model.compute_bounds(
            x=query_input, method=method)
        assert torch.isfinite(actual_lower).all()
        assert torch.isfinite(actual_upper).all()
        assert torch.all(actual_lower <= exact_lower + tolerance)
        assert torch.all(actual_upper >= exact_upper - tolerance)


@pytest.mark.parametrize(
    'lower_value,upper_value',
    ((-501.0, -500.0), (500.0, 501.0)),
    ids=('below-table', 'above-table'),
)
def test_gradient_relaxation_rejects_bounds_outside_precomputed_range(
        lower_value, upper_value):
    """Finite bounds outside the tangent-table range fail explicitly."""
    lower = torch.tensor([[lower_value]])
    upper = torch.tensor([[upper_value]])
    center = (lower + upper) / 2
    bounded_model = BoundedModule(
        NegatedGradientModel(TanhGradOp.apply), center)
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(norm=float('inf'), x_L=lower, x_U=upper),
    )

    with pytest.raises(OperatorCapabilityError, match='precomputed relaxation'):
        bounded_model.compute_bounds(x=(bounded_input,), method='CROWN')
