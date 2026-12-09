"""Tests for periodic trigonometric bound operators."""
import math

import pytest
import torch
import torch.nn as nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.linear_bound import LinearBound
from auto_LiRPA.operators.trigonometric import BoundCos, BoundSin
from auto_LiRPA.perturbations import PerturbationLpNorm


class PeriodicModel(nn.Module):
    """Apply one periodic activation elementwise."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)


class MixedPeriodicModel(nn.Module):
    """Combine Sin and Cos nodes whose input bounds have different dtypes."""

    def forward(self, x_float, x_double):
        return torch.sin(x_float).to(torch.float64) + torch.cos(x_double)


def _periodic_table_state(node):
    """Return all periodic table fields, including uninitialized entries."""
    return (
        node.all_table_x, node.d_lower, node.d_upper,
        node.xl_lower_tb, node.xl_upper_tb,
        node.xu_lower_tb, node.xu_upper_tb,
    )


def _periodic_table_tensors(node):
    """Return every tensor owned by a Sin/Cos relaxation table."""
    tensors = [node.all_table_x, node.d_lower, node.d_upper]
    for table in (
            node.xl_lower_tb, node.xl_upper_tb,
            node.xu_lower_tb, node.xu_upper_tb):
        tensors.extend(table)
    return tensors


def _exact_periodic_bounds(function, lower, upper):
    """Return exact ranges for the fixed intervals used by these tests."""
    if function is torch.sin:
        exact_lower = torch.stack((
            torch.sin(lower[0, 0]),
            torch.sin(lower[0, 1]),
            lower.new_tensor(-1),
        )).unsqueeze(0)
        exact_upper = torch.stack((
            torch.sin(upper[0, 0]),
            upper.new_tensor(1),
            upper.new_tensor(1),
        )).unsqueeze(0)
    else:
        exact_lower = torch.stack((
            torch.cos(upper[0, 0]),
            torch.cos(upper[0, 1]),
            lower.new_tensor(-1),
        )).unsqueeze(0)
        exact_upper = torch.stack((
            upper.new_tensor(1),
            upper.new_tensor(1),
            torch.cos(lower[0, 2]),
        )).unsqueeze(0)
    return exact_lower, exact_upper


@pytest.mark.parametrize('function', [torch.sin, torch.cos])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('method', ['IBP', 'CROWN', 'alpha-CROWN', 'forward'])
def test_periodic_bounds_are_default_independent(function, dtype, method):
    """Periodic bounds are sound and independent of the global default."""
    lower = torch.tensor([[-7.0, -1.0, 0.2]], dtype=dtype)
    upper = torch.tensor([[-5.0, 2.0, 6.0]], dtype=dtype)
    exact_lower, exact_upper = _exact_periodic_bounds(
        function, lower, upper)
    options = {}
    if method == 'alpha-CROWN':
        options['optimize_bound_args'] = {'iteration': 2}

    results = []
    previous_dtype = torch.get_default_dtype()
    try:
        for default_dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(default_dtype)
            center = (lower + upper) / 2
            bounded_input = BoundedTensor(
                center, PerturbationLpNorm(x_L=lower, x_U=upper))
            bounded_model = BoundedModule(
                PeriodicModel(function), center, bound_opts=options)

            lb, ub = bounded_model.compute_bounds(
                x=(bounded_input,), method=method)
            assert lb.dtype == dtype
            assert ub.dtype == dtype
            tolerance = 8 * torch.finfo(dtype).eps
            assert (lb <= exact_lower + tolerance).all()
            assert (ub >= exact_upper - tolerance).all()
            results.append((lb, ub))
    finally:
        torch.set_default_dtype(previous_dtype)

    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)


@pytest.mark.parametrize('function,node_type', [
    (torch.sin, BoundSin),
    (torch.cos, BoundCos),
])
def test_bound_methods_share_the_same_periodic_tables(function, node_type):
    """CROWN, forward, and optimized bounds reuse one valid table set."""
    lower = torch.tensor([[-7.0, -1.0, 0.2]])
    upper = torch.tensor([[-5.0, 2.0, 6.0]])
    center = (lower + upper) / 2
    bounded_input = BoundedTensor(
        center, PerturbationLpNorm(x_L=lower, x_U=upper))
    bounded_model = BoundedModule(PeriodicModel(function), center)
    node = next(
        node for node in bounded_model.nodes()
        if isinstance(node, node_type))
    assert all(table is None for table in _periodic_table_state(node))

    bounded_model.compute_bounds(x=(bounded_input,), method='CROWN')
    cached_tables = _periodic_table_tensors(node)
    assert all(table.dtype == lower.dtype for table in cached_tables)
    assert all(table.device == lower.device for table in cached_tables)

    bounded_model.compute_bounds(x=(bounded_input,), method='forward')
    assert all(
        current is cached for current, cached in zip(
            _periodic_table_tensors(node), cached_tables))

    bounded_model.set_bound_opts({
        'optimize_bound_args': {'iteration': 2}})
    bounded_model.compute_bounds(x=(bounded_input,), method='alpha-CROWN')
    assert all(
        current is cached for current, cached in zip(
            _periodic_table_tensors(node), cached_tables))


@pytest.mark.parametrize('operator', (BoundSin, BoundCos))
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_periodic_same_slope_coefficients(operator, dtype):
    """Half-period chords have the analytic parallel residual enclosure."""
    slope = 2 / math.pi
    excess = math.sqrt(1 - slope**2) - slope * math.acos(slope)
    if operator is BoundSin:
        lower = [[-math.pi / 2, 0., -4 * math.pi]]
        upper = [[math.pi / 2, math.pi, 4 * math.pi]]
        expected = [[slope, 0., 0.], [-excess, 0., -1.], [excess, 1., 1.]]
    else:
        lower = [[0., -math.pi / 2, -4 * math.pi]]
        upper = [[math.pi, math.pi / 2, 4 * math.pi]]
        expected = [[-slope, 0., 0.], [1 - excess, 0., -1.], [1 + excess, 1., 1.]]
    node = operator(options={'same_slope': True})
    node.bound_relax(LinearBound(
        lower=torch.tensor(lower, dtype=dtype),
        upper=torch.tensor(upper, dtype=dtype)), init=True)
    assert torch.equal(node.lw, node.uw)
    actual = torch.cat((node.lw, node.lb, node.ub))
    torch.testing.assert_close(
        actual, torch.tensor(expected, dtype=dtype), rtol=0,
        atol=2e-5 if dtype == torch.float32 else 1e-12)


@pytest.mark.parametrize('function,node_type', (
    (torch.sin, BoundSin), (torch.cos, BoundCos)))
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
@pytest.mark.parametrize('method', (
    'CROWN', 'forward', 'alpha-CROWN', 'forward-optimized'))
def test_periodic_same_slope_bounds(function, node_type, dtype, method):
    """Parallel lines enclose points, narrow boxes, and multiple periods."""
    centers = torch.tensor(
        [-15.2, -2 * math.pi, -math.pi, -math.pi / 2, -0.3,
         0., 0.3, math.pi / 2, math.pi, 2 * math.pi, 15.2], dtype=dtype)
    widths = torch.tensor(
        [0., 1e-6, 0.02, 0.5, 2., math.pi, 2 * math.pi, 4 * math.pi],
        dtype=dtype)
    centers, widths = torch.meshgrid(centers, widths, indexing='ij')
    lower = (centers - widths / 2).reshape(-1, 1)
    upper = (centers + widths / 2).reshape(-1, 1)
    value = (lower + upper) / 2
    x = BoundedTensor(value, PerturbationLpNorm(x_L=lower, x_U=upper))
    bounded = BoundedModule(
        PeriodicModel(function), value, bound_opts={'same_slope': True})
    kwargs = {'return_A': True} if method != 'forward-optimized' else {}
    result = bounded.compute_bounds(x=(x,), method=method, **kwargs)
    lb, ub = result[:2]
    if kwargs:
        coefficients = result[2][bounded.final_name][bounded.input_name[0]]
        assert torch.equal(coefficients['lA'], coefficients['uA'])
    node = next(n for n in bounded.nodes() if isinstance(n, node_type))
    assert torch.equal(node.lw, node.uw)
    samples = lower + (upper - lower) * torch.linspace(0., 1., 301, dtype=dtype)
    truth = function(samples)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    assert (node.lw * samples + node.lb <= truth + tolerance).all()
    assert (node.uw * samples + node.ub >= truth - tolerance).all()
    assert (lb <= truth.min(dim=1, keepdim=True).values + tolerance).all()
    assert (ub >= truth.max(dim=1, keepdim=True).values - tolerance).all()
    reused = bounded.compute_bounds(method=method, **kwargs)
    torch.testing.assert_close(reused[0], lb, rtol=0, atol=0)
    torch.testing.assert_close(reused[1], ub, rtol=0, atol=0)


@pytest.mark.parametrize('operator,function', (
    (BoundSin, torch.sin), (BoundCos, torch.cos)))
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_periodic_same_slope_large_angles_and_endpoint_gradients(
        operator, function, dtype):
    """Large phases and finite intervals keep bounds and gradients finite."""
    lower = torch.tensor(
        [[0., 0.1, math.pi / 2, -3., 1e8, -torch.finfo(dtype).max]],
        dtype=dtype, requires_grad=True)
    upper = torch.tensor(
        [[0., 0.100001, math.pi / 2 + 1e-6, -2., 1e8 + 1.,
          torch.finfo(dtype).max]], dtype=dtype, requires_grad=True)
    node = operator(options={'same_slope': True})
    node.bound_relax(LinearBound(lower=lower, upper=upper), init=True)
    endpoints = torch.stack((lower, upper))
    truth = function(endpoints)
    assert torch.isfinite(torch.stack((node.lw, node.uw, node.lb, node.ub))).all()
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    assert (node.lw * endpoints + node.lb <= truth + tolerance).all()
    assert (node.uw * endpoints + node.ub >= truth - tolerance).all()
    for bound in (node.lw * lower + node.lb, node.uw * upper + node.ub):
        gradients = torch.autograd.grad(
            bound.sum(), (lower, upper), retain_graph=True)
        assert all(torch.isfinite(gradient).all() for gradient in gradients)
        derivative_at_zero = 1. if operator is BoundSin else 0.
        torch.testing.assert_close(
            gradients[0][0, 0] + gradients[1][0, 0],
            lower.new_tensor(derivative_at_zero), rtol=0, atol=tolerance)


@pytest.mark.parametrize('function,node_type', (
    (torch.sin, BoundSin), (torch.cos, BoundCos)))
def test_periodic_same_slope_reuses_input_and_preserves_adaptive_state(
        function, node_type):
    """Fixed bounds ignore saved adaptive alpha and preserve its table cache."""
    lower = torch.tensor([[-7., -1., 0.2]])
    upper = torch.tensor([[-5., 2., 6.]])
    value = (lower + upper) / 2
    x = BoundedTensor(value, PerturbationLpNorm(x_L=lower, x_U=upper))
    bounded = BoundedModule(PeriodicModel(function), value, bound_opts={
        'optimize_bound_args': {'iteration': 2}})
    bounded.compute_bounds(x=(x,), method='alpha-CROWN')
    node = next(n for n in bounded.nodes() if isinstance(n, node_type))
    alpha = {key: a.detach().clone() for key, a in node.alpha.items()}
    tables = _periodic_table_tensors(node)
    bounded.set_bound_opts({'same_slope': True})
    fixed = bounded.compute_bounds(method='CROWN', reuse_alpha=True)
    for method in ('alpha-CROWN', 'forward-optimized'):
        actual = bounded.compute_bounds(method=method)
        torch.testing.assert_close(actual[0], fixed[0])
        torch.testing.assert_close(actual[1], fixed[1])
    for key, original in alpha.items():
        torch.testing.assert_close(node.alpha[key], original, rtol=0, atol=0)
    bounded.set_bound_opts({'same_slope': False})
    adaptive = bounded.compute_bounds(method='CROWN', reuse_alpha=True)
    repeated = bounded.compute_bounds(method='CROWN', reuse_alpha=True)
    for actual, expected in zip(repeated, adaptive):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(current is cached for current, cached in zip(
        _periodic_table_tensors(node), tables))


@pytest.mark.parametrize('function', (torch.sin, torch.cos))
@pytest.mark.parametrize('method,reuse_method', (
    ('alpha-CROWN', 'CROWN'), ('forward-optimized', 'forward')))
def test_periodic_same_slope_with_optimized_relu(function, method, reuse_method):
    """Fixed periodic lines compose with optimized ReLU and signed weights."""
    first, last = nn.Linear(2, 2), nn.Linear(2, 1)
    with torch.no_grad():
        first.weight.copy_(torch.tensor([[1., 2.], [-0.5, 1.]]))
        first.bias.copy_(torch.tensor([0.2, 1.]))
        last.weight.copy_(torch.tensor([[1., -1.]]))
        last.bias.fill_(0.1)
    model = nn.Sequential(first, nn.ReLU(), PeriodicModel(function), last)
    lower, upper = torch.tensor([[-2., -1.]]), torch.tensor([[1., 2.]])
    value = (lower + upper) / 2
    x = BoundedTensor(value, PerturbationLpNorm(x_L=lower, x_U=upper))
    bounded = BoundedModule(model, value, bound_opts={
        'same_slope': True, 'optimize_bound_args': {'iteration': 3}})
    optimized = bounded.compute_bounds(x=(x,), method=method)
    reused = bounded.compute_bounds(method=reuse_method, reuse_alpha=True)
    repeated = bounded.compute_bounds(method=reuse_method, reuse_alpha=True)
    points = torch.cartesian_prod(torch.linspace(-2., 1., 41),
                                  torch.linspace(-1., 2., 41))
    truth = model(points)
    for lb, ub in (optimized, reused):
        assert lb.item() <= truth.min().item() + 1e-5
        assert ub.item() >= truth.max().item() - 1e-5
    for actual, expected in zip(repeated, reused):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_each_periodic_node_owns_tables_in_mixed_dtype_graph():
    """Sin and Cos tables follow their own inputs in a mixed-dtype graph."""
    inputs = (
        torch.tensor([[0.1, -0.2]], dtype=torch.float32),
        torch.tensor([[0.2, -0.1]], dtype=torch.float64),
    )
    bounded_model = BoundedModule(MixedPeriodicModel(), inputs)
    bounded_inputs = tuple(
        BoundedTensor(
            value,
            PerturbationLpNorm(x_L=value - 0.1, x_U=value + 0.1),
        )
        for value in inputs
    )

    lower, upper = bounded_model.compute_bounds(
        x=bounded_inputs, method='CROWN')
    nodes = {
        type(node): node for node in bounded_model.nodes()
        if isinstance(node, (BoundSin, BoundCos))
    }

    assert set(nodes) == {BoundSin, BoundCos}
    assert all(
        tensor.dtype == torch.float32
        for tensor in _periodic_table_tensors(nodes[BoundSin]))
    assert all(
        tensor.dtype == torch.float64
        for tensor in _periodic_table_tensors(nodes[BoundCos]))
    assert all(
        tensor.device.type == 'cpu'
        for node in nodes.values()
        for tensor in _periodic_table_tensors(node))
    assert lower.dtype == torch.float64
    assert upper.dtype == torch.float64

    sin_lower = bounded_inputs[0].ptb.x_L
    sin_upper = bounded_inputs[0].ptb.x_U
    cos_lower = bounded_inputs[1].ptb.x_L
    cos_upper = bounded_inputs[1].ptb.x_U
    exact_lower = (
        torch.sin(sin_lower).to(torch.float64)
        + torch.minimum(torch.cos(cos_lower), torch.cos(cos_upper)))
    exact_upper = (
        torch.sin(sin_upper).to(torch.float64)
        + torch.maximum(torch.cos(cos_lower), torch.cos(cos_upper)))
    tolerance = 8 * torch.finfo(torch.float32).eps
    assert (lower <= exact_lower + tolerance).all()
    assert (upper >= exact_upper - tolerance).all()
