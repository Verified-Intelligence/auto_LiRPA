"""Soundness checks for graph-wide same-slope relaxations."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.linear_bound import LinearBound
from auto_LiRPA.operators.base import OperatorCapabilityError
from auto_LiRPA.operators.gelu import GELU, BoundGelu
from auto_LiRPA.operators.s_shaped import BoundAtan, BoundSigmoid, BoundTanh
from auto_LiRPA.operators.trigonometric import BoundCos, BoundSin
from auto_LiRPA.perturbations import PerturbationLpNorm
from testcase import DEFAULT_DEVICE


class Atan(nn.Module):
    def forward(self, x):
        return torch.atan(x)


class Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)


class Cos(nn.Module):
    def forward(self, x):
        return torch.cos(x)


class MirrorTanh(nn.Module):
    """A network whose maximum occurs inside the perturbed interval."""

    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(1, 2)
        self.linear2 = nn.Linear(2, 1)
        with torch.no_grad():
            self.linear1.weight.copy_(torch.tensor([[1.], [-1.]]))
            self.linear1.bias.fill_(1.3)
            self.linear2.weight.fill_(1.)
            self.linear2.bias.zero_()

    def forward(self, x):
        return self.linear2(torch.tanh(self.linear1(x)))


class ReluExp(nn.Module):
    def forward(self, x):
        return torch.exp(torch.relu(x))


ACTIVATIONS = (
    pytest.param(nn.Tanh, torch.tanh, id='tanh'),
    pytest.param(nn.Sigmoid, torch.sigmoid, id='sigmoid'),
    pytest.param(Atan, torch.atan, id='atan'),
    pytest.param(Sin, torch.sin, id='sin'),
    pytest.param(Cos, torch.cos, id='cos'),
    pytest.param(GELU, F.gelu, id='gelu'),
)


def _bounded_input(lower, upper):
    value = (lower + upper) / 2
    return BoundedTensor(
        value, PerturbationLpNorm(x_L=lower, x_U=upper))


def _same_slope_A(model, lower, upper, method):
    bounded_model = BoundedModule(
        model, torch.empty_like(lower),
        bound_opts={'same_slope': True},
        device=DEFAULT_DEVICE)
    output_name = bounded_model.output_name[0]
    input_name = bounded_model.input_name[0]
    kwargs = {'return_A': True}
    if method == 'CROWN':
        kwargs['needed_A_dict'] = {output_name: [input_name]}
    _, _, A = bounded_model.compute_bounds(
        x=(_bounded_input(lower, upper),), method=method, **kwargs)
    return A[output_name][input_name]


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
@pytest.mark.parametrize('module,function', ACTIVATIONS)
@pytest.mark.parametrize('method', ('CROWN', 'forward'))
def test_same_slope_lines_enclose_s_shaped_function(
        module, function, dtype, method):
    """Parallel lines enclose each activation across narrow and wide boxes."""
    centers = torch.tensor(
        [-13.6517, -3., -1.3, -0.658479, 0., 0.658479, 1.3, 3., 13.6517],
        dtype=dtype, device=DEFAULT_DEVICE)
    widths = torch.tensor(
        [0., 1e-6, 2e-3, 9.7966e-3, 0.2, 2., 10.],
        dtype=dtype, device=DEFAULT_DEVICE)
    centers, widths = torch.meshgrid(centers, widths, indexing='ij')
    centers = centers.reshape(-1, 1)
    half_widths = widths.reshape(-1, 1) / 2
    lower, upper = centers - half_widths, centers + half_widths

    A = _same_slope_A(module(), lower, upper, method)
    lA = A['lA'].reshape(-1)
    uA = A['uA'].reshape(-1)
    lbias = A['lbias'].reshape(-1)
    ubias = A['ubias'].reshape(-1)
    assert torch.equal(lA, uA)

    offsets = torch.linspace(
        -1., 1., 201, dtype=dtype, device=DEFAULT_DEVICE)
    samples = centers + half_widths * offsets
    values = function(samples)
    lower_lines = lA[:, None] * samples + lbias[:, None]
    upper_lines = uA[:, None] * samples + ubias[:, None]
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    assert (lower_lines <= values + tolerance).all()
    assert (upper_lines >= values - tolerance).all()


@pytest.mark.parametrize('method', ('CROWN', 'forward'))
def test_same_slope_is_preserved_across_supported_activations(method):
    """A supported activation composition preserves parallel coefficients."""
    lower = torch.tensor([[-1.]], device=DEFAULT_DEVICE)
    upper = torch.tensor([[2.]], device=DEFAULT_DEVICE)
    A = _same_slope_A(
        nn.Sequential(nn.ReLU(), nn.Tanh()), lower, upper, method)
    assert torch.equal(A['lA'], A['uA'])


@pytest.mark.parametrize('method', ('CROWN', 'forward'))
def test_same_slope_rejects_unsupported_activation(method):
    """Every nonlinear relaxation on the target graph supports the mode."""
    lower = torch.tensor([[-1.]], device=DEFAULT_DEVICE)
    upper = torch.tensor([[2.]], device=DEFAULT_DEVICE)
    bounded_model = BoundedModule(
        ReluExp(), torch.empty_like(lower),
        bound_opts={'same_slope': True}, device=DEFAULT_DEVICE)

    with pytest.raises(OperatorCapabilityError):
        bounded_model.compute_bounds(
            x=(_bounded_input(lower, upper),), method=method)


@pytest.mark.parametrize('method', ('dynamic-forward', 'forward-optimized'))
def test_same_slope_forward_methods_enclose_relu(method):
    """Forward methods preserve sound shared-slope ReLU bounds."""
    lower = torch.tensor([[-1.]], device=DEFAULT_DEVICE)
    upper = torch.tensor([[2.]], device=DEFAULT_DEVICE)
    bounded_model = BoundedModule(
        nn.ReLU(), torch.empty_like(lower),
        bound_opts={'same_slope': True}, device=DEFAULT_DEVICE)

    output_lower, output_upper = bounded_model.compute_bounds(
        x=(_bounded_input(lower, upper),), method=method)
    samples = torch.relu(torch.linspace(
        lower.item(), upper.item(), 101, device=DEFAULT_DEVICE))
    assert output_lower <= samples.min()
    assert output_upper >= samples.max()


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
@pytest.mark.parametrize(
    'operator,derivative_at_zero',
    ((BoundTanh, 1.), (BoundSigmoid, 0.25), (BoundAtan, 1.),
     (BoundSin, 1.), (BoundCos, 0.), (BoundGelu, 0.5)))
def test_same_slope_bounds_have_finite_gradients(
        operator, derivative_at_zero, dtype):
    """Both affine bounds support backpropagation through input endpoints."""
    # At zero and on narrow boxes around it, the chord slope can equal the
    # maximum derivative. Ordinary boxes also exercise both curvature regions.
    lower = torch.tensor(
        [[0., 0., -1e-6, -2., 0.2]], dtype=dtype, requires_grad=True)
    upper = torch.tensor(
        [[0., 1e-6, 1e-6, -0.2, 2.]], dtype=dtype, requires_grad=True)
    node = operator(options={'same_slope': True})
    node.bound_relax(LinearBound(lower=lower, upper=upper), init=True)

    for bound in (node.lw * lower + node.lb, node.uw * upper + node.ub):
        assert torch.isfinite(bound).all()
        gradients = torch.autograd.grad(
            bound.sum(), (lower, upper), retain_graph=True)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        # Moving both endpoints of an exact interval differentiates f itself.
        torch.testing.assert_close(
            gradients[0][0, 0] + gradients[1][0, 0],
            lower.new_tensor(derivative_at_zero))


def test_same_slope_bounds_contain_interior_maximum():
    """CROWN contains the reachable maximum of two mirrored tanh neurons."""
    dtype = torch.float64
    lower = torch.tensor([[-1e-3]], dtype=dtype, device=DEFAULT_DEVICE)
    upper = -lower
    model = MirrorTanh().to(dtype)
    bounded_model = BoundedModule(
        model, torch.empty_like(lower),
        bound_opts={'same_slope': True},
        device=DEFAULT_DEVICE)
    _, output_upper = bounded_model.compute_bounds(
        x=(_bounded_input(lower, upper),), method='CROWN')
    reachable = model(torch.zeros_like(lower))
    assert output_upper >= reachable - 1e-12


def test_saturated_same_slope_bounds_shrink_with_input_box():
    """Nested boxes around a saturated tanh avoid abrupt relaxation growth."""
    dtype = torch.float64
    widths = torch.tensor(
        [1e-3, 7.4989e-4, 5.6234e-4, 3.1623e-4,
         2.3714e-4, 1.7783e-4, 1.3335e-4],
        dtype=dtype, device=DEFAULT_DEVICE).reshape(-1, 1)
    centers = torch.full_like(widths, 13.6517)
    lower, upper = centers - widths / 2, centers + widths / 2
    bounded_model = BoundedModule(
        nn.Tanh(), torch.empty_like(lower),
        bound_opts={'same_slope': True},
        device=DEFAULT_DEVICE)
    output_lower, output_upper = bounded_model.compute_bounds(
        x=(_bounded_input(lower, upper),), method='CROWN')
    bound_widths = (output_upper - output_lower).reshape(-1)
    assert (bound_widths[1:] <= bound_widths[:-1] + 1e-12).all()


@pytest.mark.parametrize(
    'optimized_method,fixed_method',
    (('alpha-CROWN', 'CROWN'), ('forward-optimized', 'forward')))
@pytest.mark.parametrize('activation', (
    nn.Tanh, nn.Sigmoid, Atan,
    pytest.param(lambda: nn.Linear(1, 1), id='linear')))
def test_parameter_free_same_slope_optimization_uses_fixed_relaxation(
        activation, optimized_method, fixed_method):
    """Parameter-free optimization matches fixed bounds on fresh and reused input."""
    lower = torch.tensor([[-1.]], device=DEFAULT_DEVICE)
    upper = torch.tensor([[1.]], device=DEFAULT_DEVICE)
    model = activation()
    bounded_model = BoundedModule(
        model, torch.empty_like(lower),
        bound_opts={'same_slope': True}, device=DEFAULT_DEVICE)

    bounded_input = _bounded_input(lower, upper)
    optimized = bounded_model.compute_bounds(
        x=(bounded_input,), method=optimized_method)
    reused = bounded_model.compute_bounds(method=optimized_method)
    fixed = bounded_model.compute_bounds(
        x=(bounded_input,), method=fixed_method)
    results = [optimized, reused]
    if isinstance(model, nn.Linear):
        bounded_model.compute_bounds(x=(bounded_input,), method='dynamic-forward')
        results.append(bounded_model.compute_bounds(method=optimized_method))
    for bounds in results:
        torch.testing.assert_close(bounds[0], fixed[0])
        torch.testing.assert_close(bounds[1], fixed[1])


@pytest.mark.parametrize(
    'optimized_method,reuse_method',
    (('alpha-CROWN', 'CROWN'), ('forward-optimized', 'forward')))
def test_mixed_same_slope_relaxations_reuse_optimized_parameters(
        optimized_method, reuse_method):
    """Optimized ReLU and fixed tanh bounds remain sound on input reuse."""
    # Columns 0 and 3 are unstable; columns 1 and 2 are stable. Their union
    # across the batch selects sparse-feature alpha under the default options.
    lower = torch.tensor([[-1., 1., -3., -2.], [-2., 2., -4., -3.]])
    upper = torch.tensor([[2., 3., -1., 1.], [1., 4., -2., 2.]])
    model = nn.Sequential(nn.ReLU(), nn.Tanh())
    bounded_model = BoundedModule(
        model, torch.zeros_like(lower), device='cpu', bound_opts={
            'same_slope': True,
            'optimize_bound_args': {'iteration': 3},
        })
    optimized = bounded_model.compute_bounds(
        x=(_bounded_input(lower, upper),), method=optimized_method)
    # Each coordinate is monotone, so endpoint evaluation gives the exact
    # output range even though the two activations use different alpha policies.
    exact_lower, exact_upper = model(lower), model(upper)
    reused = bounded_model.compute_bounds(
        method=reuse_method, reuse_alpha=True)
    repeated = bounded_model.compute_bounds(
        method=reuse_method, reuse_alpha=True)
    for actual, expected in zip(repeated, reused):
        torch.testing.assert_close(actual, expected)
    for actual_lower, actual_upper in (optimized, reused):
        assert (actual_lower <= exact_lower + 1e-6).all()
        assert (actual_upper >= exact_upper - 1e-6).all()


def test_s_shaped_same_slope_ignores_adaptive_alpha_state():
    """Fixed shared-slope bounds are independent of saved adaptive alpha."""
    lower = torch.tensor([[-1.]], device=DEFAULT_DEVICE)
    upper = torch.tensor([[1.]], device=DEFAULT_DEVICE)
    bounded_input = _bounded_input(lower, upper)
    bounded_model = BoundedModule(
        nn.Tanh(), torch.empty_like(lower),
        bound_opts={'optimize_bound_args': {'iteration': 1}},
        device=DEFAULT_DEVICE)
    bounded_model.compute_bounds(
        x=(bounded_input,), method='alpha-CROWN')
    bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN', reuse_alpha=True)
    bounded_model.set_bound_opts({'same_slope': True})

    reused = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN', reuse_alpha=True)
    fresh = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN')
    torch.testing.assert_close(reused[0], fresh[0])
    torch.testing.assert_close(reused[1], fresh[1])


@pytest.mark.parametrize('operator,function', (
    (BoundSin, torch.sin), (BoundCos, torch.cos), (BoundGelu, F.gelu)))
def test_same_slope_lines_touch_the_function(operator, function):
    """Each line touches the function, on boxes from a point to width 24: the
    strip is the narrowest one with the chord slope."""
    dtype = torch.float64
    torch.manual_seed(11)
    middle = (torch.rand(1, 3000, dtype=dtype) * 2 - 1) * 9
    half = torch.rand(1, 3000, dtype=dtype) ** 3 * 12
    half[0, :20] = 0.
    lower, upper = middle - half, middle + half
    node = operator(options={'same_slope': True})
    node.bound_relax(LinearBound(lower=lower, upper=upper), init=True)
    lw, lb, uw, ub = (torch.broadcast_to(value, lower.shape)[0]
                      for value in (node.lw, node.lb, node.uw, node.ub))
    assert torch.equal(lw, uw)

    grid = torch.linspace(0, 1, 4001, dtype=dtype)
    points = lower[0] + (upper - lower)[0] * grid[:, None]
    values = function(points)
    below = values - (lw * points + lb)
    above = uw * points + ub - values
    assert below.min() >= -1e-12 and above.min() >= -1e-12
    # Grid points are at most 0.006 apart, so the grid misses a point of
    # tangency by at most 0.003, i.e. a gap below 0.003^2.
    assert below.min(0).values.max() <= 2e-4
    assert above.min(0).values.max() <= 2e-4
