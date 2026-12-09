"""Test one dimensional activation functions (e.g., ReLU, tanh, exp, sin, etc)"""
import pytest
import torch
import torch.nn as nn
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.linear_bound import LinearBound
from auto_LiRPA.operators.convex_concave import BoundExp, BoundLog, BoundSqrt
from auto_LiRPA.operators.gelu import BoundGelu
from auto_LiRPA.operators.s_shaped import (
    BoundAtan, BoundSigmoid, BoundTanh, TanhGradOp, SigmoidGradOp,
)
from auto_LiRPA.operators.trigonometric import BoundCos, BoundSin
from auto_LiRPA.perturbations import *
from auto_LiRPA.utils import logger
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE

# Wrap the computation with a nn.Module
class test_model(nn.Module):
    def __init__(self, act_func):
        super().__init__()
        self.act_func = act_func

    def forward(self, x):
        return self.act_func(x)

def pow_2(x):
    return torch.pow(x, 2)

def pow_3(x):
    return torch.pow(x, 3)

class GELUOp(torch.autograd.Function):
    @staticmethod
    def symbolic(g, x):
        return g.op('custom::Gelu', x)

    @staticmethod
    def forward(ctx, x):
        return torch.nn.functional.gelu(x)

def GELU(x):
    return GELUOp.apply(x)

# The original tanhgrad and sigmoidgrad also take in the gradient from the following layer
# and multiply it. Here we only implement the part that computes the local gradient.
def tanhgrad(x):
    return TanhGradOp.apply(x)

def sigmoidgrad(x):
    return SigmoidGradOp.apply(x)


def _activation_A(model, bounded_input, method):
    output_name, input_name = model.output_name[0], model.input_name[0]
    kwargs = {'return_A': True}
    if method == 'CROWN':
        kwargs['needed_A_dict'] = {output_name: [input_name]}
    _, _, A = model.compute_bounds(
        x=(bounded_input,), method=method, **kwargs)
    return A[output_name][input_name]


@pytest.mark.parametrize('operator,start,secant_side', (
    pytest.param(BoundTanh, -1., 'upper', id='tanh'),
    pytest.param(BoundSigmoid, -1., 'upper', id='sigmoid'),
    pytest.param(BoundAtan, -1., 'upper', id='atan'),
    pytest.param(BoundSin, -0.5, 'upper', id='sin'),
    pytest.param(BoundCos, 0.5, 'lower', id='cos'),
    pytest.param(BoundExp, 0.5, 'upper', id='exp'),
    pytest.param(BoundLog, 0.5, 'lower', id='log'),
    pytest.param(BoundSqrt, 0.5, 'lower', id='sqrt'),
    pytest.param(BoundGelu, -2., 'lower', id='gelu'),
))
def test_activation_secants_interpolate_endpoints(operator, start, secant_side):
    """Secants interpolate narrow and ordinary boxes; point boxes stay exact."""
    # Each box stays in one curvature region. The middle coordinate is fixed.
    lower = torch.full((1, 3), start, dtype=torch.float64, requires_grad=True)
    upper = (lower.detach() + lower.new_tensor([[3e-9, 0., 0.1]])).requires_grad_()
    node = operator(options={})
    node.bound_relax(LinearBound(lower=lower, upper=upper), init=True)
    endpoints = torch.stack((lower, upper))
    slope, bias = ((node.lw, node.lb) if secant_side == 'lower'
                   else (node.uw, node.ub))
    torch.testing.assert_close(
        slope * endpoints + bias, node.forward(endpoints), rtol=0, atol=1e-14)

    # Endpoints and midpoint exercise both affine enclosures and exact points.
    points = torch.stack((lower, (lower + upper) / 2, upper))
    values = node.forward(points)
    assert (node.lw * points + node.lb <= values + 1e-14).all()
    assert (node.uw * points + node.ub >= values - 1e-14).all()
    (node.lw + node.lb + node.uw + node.ub).sum().backward()
    assert torch.isfinite(lower.grad).all()
    assert torch.isfinite(upper.grad).all()


@pytest.mark.parametrize('method', ('IBP', 'forward', 'CROWN', 'alpha-CROWN'))
def test_exp_bounds_enclose_narrow_and_point_inputs(method):
    """Exp bounds enclose both endpoints for narrow, point, and ordinary boxes."""
    lower = torch.tensor([[-0.5], [0.], [0.5], [0.]], dtype=torch.float64)
    upper = lower + lower.new_tensor([[3e-9], [3e-13], [0.], [0.1]])
    center = (lower + upper) / 2
    model = BoundedModule(
        test_model(torch.exp), center, device='cpu',
        bound_opts={'optimize_bound_args': {'iteration': 2}})
    x = BoundedTensor(center, PerturbationLpNorm(x_L=lower, x_U=upper))
    lb, ub = model.compute_bounds(x=(x,), method=method)
    assert (lb <= torch.exp(lower) + 1e-14).all()
    assert (ub >= torch.exp(upper) - 1e-14).all()
    if method != 'alpha-CROWN':
        reused = model.compute_bounds(method=method)
        torch.testing.assert_close(reused[0], lb, rtol=0, atol=0)
        torch.testing.assert_close(reused[1], ub, rtol=0, atol=0)


class Test1DActivation(TestCase):
    def __init__(self, methodName='runTest', device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName, device=device, dtype=dtype)

    def create_test(self, act_func, low, high, ntests=1000, nsamples=1000,
                    method='IBP', relu_lower_bound_init='adaptive',
                    same_slope=False, input_lb=None, input_ub=None):
        print(f'Testing activation {act_func} (method {method}, '
              f'relu_lower_bound_init {relu_lower_bound_init}, '
              f'same_slope {same_slope})')

        model = test_model(act_func)
        image = torch.zeros(1, ntests)
        bounded_model = BoundedModule(
            model, image, bound_opts={
                'optimize_bound_args': {'iteration': 2},
                'relu': {'lower_bound_init': relu_lower_bound_init},
                'same_slope': same_slope,
            }, device=self.default_device)

        if input_lb is None or input_ub is None:
            # Generate randomly bounded inputs.
            p = torch.rand(1, ntests) * (high - low) + low
            q = torch.rand(1, ntests) * (high - low) + low
            input_lb = torch.min(p, q)
            input_ub = torch.max(p, q)
        else:
            low, high = torch.min(input_lb), torch.max(input_ub)
        input_center = (input_lb + input_ub) / 2.0
        ptb = PerturbationLpNorm(norm=float("inf"), eps=None, x_L=input_lb, x_U=input_ub)
        ptb_data = BoundedTensor(input_center, ptb)

        # Generate reference results.
        table = act_func(torch.linspace(start=low, end=high, steps=nsamples+1))
        def lookup(l, u):
            assert torch.all(u <= high)
            assert torch.all(l >= low)
            shape = l.size()
            l = l.squeeze()
            u = u.squeeze()
            # select all sample points between l and u.
            low_index = torch.ceil((l - low) / (high - low) * nsamples).int()  # Make sure we do not have index 0.
            high_index = torch.floor((u - low) / (high - low) * nsamples).int()
            real_lb = torch.empty_like(l)
            real_ub = torch.empty_like(u)
            for i, (li, hi) in enumerate(zip(low_index, high_index)):
                if li == hi + 1:
                    # Not enough precision. l and u are too close so we cannot tell.
                    real_lb[i] = float("inf")
                    real_ub[i] = float("-inf")
                else:
                    selected = table[li : hi+1]
                    real_lb[i] = torch.min(selected)
                    real_ub[i] = torch.max(selected)
            real_lb = real_lb.view(*shape)
            real_ub = real_ub.view(*shape)
            return real_lb, real_ub

        # These are reference results. IBP results should be very close to these.
        # Linear bound results can be looser than these.
        ref_forward = model(input_center)
        ref_output_lb, ref_output_ub = lookup(input_lb, input_ub)

        # Get bounding results.
        forward = bounded_model(ptb_data)
        output_lb, output_ub = bounded_model.compute_bounds(
            x=(ptb_data,), method=method)
        bounded_model.set_bound_opts({
            'optimize_bound_args': {'iteration': 2, 'init_alpha': True},
        })

        # Compare.
        assert torch.allclose(forward, ref_forward)
        for i in range(ntests):
            show = False
            if output_ub[0,i] < ref_output_ub[0,i] - 1e-5:
                logger.warning(f'upper bound is wrong {ref_output_ub[0,i] - output_ub[0,i]}')
                show = True
            if output_lb[0,i] > ref_output_lb[0,i] + 1e-5:
                logger.warning(f'lower bound is wrong {output_lb[0,i] - ref_output_lb[0,i]}')
                show = True
            if show:
                logger.warning(f'input_lb={input_lb[0,i]:8.3f}, input_ub={input_ub[0,i]:8.3f}, lb={output_lb[0,i]:8.3f}, ref_lb={ref_output_lb[0,i]:8.3f}, ub={output_ub[0,i]:8.3f}, ref_ub={ref_output_ub[0,i]:8.3f}')
        assert torch.all(output_ub + 1e-5 >= ref_output_ub)
        assert torch.all(output_lb - 1e-5 <= ref_output_lb)

    def test_acts(self):
        for i, act_func in enumerate([torch.nn.functional.relu,
                         torch.sin, torch.cos,
                         torch.tanh, torch.sigmoid, torch.arctan,
                         torch.exp, pow_2, pow_3,
                         torch.sign, GELU, torch.nn.functional.hardtanh,
                         tanhgrad, sigmoidgrad]):
            low, high = -10, 10
            if act_func == torch.reciprocal:
                # So far only positive values are supported.
                low = 0.01
            self.create_test(act_func=act_func, low=low, high=high, method='IBP')
            self.create_test(act_func=act_func, low=low, high=high, method='CROWN')
            if act_func not in [torch.exp, torch.sign, torch.sin, torch.cos, tanhgrad, sigmoidgrad]:
                # Use optimized bounds
                self.create_test(act_func=act_func, low=low, high=high,
                                 method='CROWN-Optimized')
            if act_func in [torch.sin, torch.cos]:
                test_samples = 10
                for _ in range(test_samples):
                    self.create_test(act_func=act_func, low=low, high=high, method='CROWN-Optimized')

            if act_func in [torch.nn.functional.relu]:
                self.create_test(act_func=act_func, low=low, high=high, method='Dynamic-Forward')
            if act_func in [torch.nn.functional.relu, torch.tanh]:
                self.create_test(
                    act_func=act_func, low=low, high=high, method='CROWN',
                    same_slope=True)

        print('Testing activations with large input range')
        for act_func in [torch.sin, torch.tanh,
                        pow_3, GELU]:
            low, high = -600, 600
            self.create_test(act_func=act_func, low=low, high=high, method='CROWN')


@pytest.mark.parametrize('method', ('IBP', 'forward', 'CROWN', 'CROWN-Optimized'))
def test_tan_bounds_enclose_pole_free_intervals(method):
    """Tan bounds enclose each monotone branch, including alpha reuse."""
    # Columns cover crossing-zero, positive, and negative intervals in each
    # period. Their tan images extend beyond the principal angle interval.
    periods = torch.tensor([[-torch.pi], [0.], [torch.pi]], dtype=torch.float64)
    input_lower = periods + torch.tensor([[-1.2, 0.1, -1.5]], dtype=torch.float64)
    input_upper = periods + torch.tensor([[1.2, 1.5, -0.2]], dtype=torch.float64)
    center = (input_lower + input_upper) / 2
    model = BoundedModule(
        test_model(torch.tan), center, device='cpu',
        bound_opts={'optimize_bound_args': {'iteration': 2}})
    bounded_input = BoundedTensor(
        center, PerturbationLpNorm(x_L=input_lower, x_U=input_upper))
    bounds = [model.compute_bounds(x=(bounded_input,), method=method)]
    if method == 'CROWN-Optimized':
        bounds.append(model.compute_bounds(method='CROWN', reuse_alpha=True))

    # Tan is increasing between adjacent poles; endpoints are its exact extrema.
    expected_lower, expected_upper = torch.tan(input_lower), torch.tan(input_upper)
    for lower, upper in bounds:
        assert torch.isfinite(lower).all()
        assert torch.isfinite(upper).all()
        assert (lower <= expected_lower + 1e-10).all()
        assert (upper >= expected_upper - 1e-10).all()


def test_same_slope_overrides_relu_initialization():
    """The global same-slope mode overrides ReLU initialization choices."""
    lower = torch.tensor([[-1.]])
    upper = torch.tensor([[3.]])
    bounded_input = BoundedTensor(
        torch.zeros_like(lower),
        PerturbationLpNorm(x_L=lower, x_U=upper))

    for method in ('CROWN', 'forward'):
        results = []
        for initialization in ('adaptive', 'zero-lb', 'one-lb'):
            model = BoundedModule(
                test_model(torch.nn.functional.relu), torch.zeros_like(lower),
                bound_opts={
                    'relu': {'lower_bound_init': initialization},
                    'same_slope': True,
                })
            result = _activation_A(model, bounded_input, method)
            results.append(tuple(
                result[key] for key in ('lA', 'uA', 'lbias', 'ubias')))

        for result in results[1:]:
            for actual, expected in zip(result, results[0]):
                torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            results[0][0], torch.full_like(results[0][0], 0.75))
        torch.testing.assert_close(results[0][0], results[0][1])


@pytest.mark.parametrize('same_slope', (False, True))
@pytest.mark.parametrize('sparse', (False, True))
@pytest.mark.parametrize('shape', ((4,), (2, 2), (1, 2, 2)))
def test_relu_forward_optimization_and_alpha_reuse(same_slope, sparse, shape):
    """Dense and sparse alpha preserve sound bounds on each activation layout."""
    lower = torch.tensor([[-1., 1., -3., -2.], [-2., 2., -4., 1.]]).reshape(2, *shape)
    upper = torch.tensor([[2., 3., -1., 1.], [1., 4., -2., 3.]]).reshape(2, *shape)
    bounded_input = BoundedTensor(
        (lower + upper) / 2, PerturbationLpNorm(x_L=lower, x_U=upper))
    model = BoundedModule(
        torch.nn.ReLU(), torch.zeros_like(lower), device='cpu', bound_opts={
            'same_slope': same_slope, 'sparse_features_alpha': sparse,
            'optimize_bound_args': {'iteration': 2}})
    for warm in (False, True):
        if warm:
            model.compute_bounds(x=(bounded_input,), method='CROWN')
        optimized = model.compute_bounds(
            x=(bounded_input,), method='forward-optimized')
        reused = model.compute_bounds(method='forward', reuse_alpha=True)
        repeated = model.compute_bounds(method='forward', reuse_alpha=True)
        for actual, expected in zip(repeated, reused):
            torch.testing.assert_close(actual, expected)
        for lb, ub in (optimized, reused):
            assert (lb <= torch.relu(lower).flatten(1) + 1e-6).all()
            assert (ub >= torch.relu(upper).flatten(1) - 1e-6).all()


def test_relu_lower_bound_initialization():
    """ReLU initialization selects the configured fixed lower slopes."""
    lower = torch.tensor([[-3.], [-1.]])
    upper = torch.tensor([[1.], [3.]])
    bounded_input = BoundedTensor(
        torch.zeros_like(lower),
        PerturbationLpNorm(x_L=lower, x_U=upper))
    expected = {
        'adaptive': torch.tensor([0., 1.]),
        'zero-lb': torch.tensor([0., 0.]),
        'one-lb': torch.tensor([1., 1.]),
    }

    for method in ('CROWN', 'forward'):
        for initialization, expected_slope in expected.items():
            model = BoundedModule(
                test_model(torch.nn.functional.relu), torch.zeros_like(lower),
                bound_opts={'relu': {'lower_bound_init': initialization}})
            result = _activation_A(model, bounded_input, method)
            torch.testing.assert_close(
                result['lA'].reshape(-1), expected_slope)


@pytest.mark.parametrize('slope,dtype', [
    (0., torch.float64), (0.01, torch.float32), (1., torch.float64),
], ids=['relu', 'default', 'identity'])
@pytest.mark.parametrize('method', ['IBP', 'forward', 'CROWN', 'alpha-CROWN'])
def test_leaky_relu_bounds_preserve_supported_branch_slopes(slope, dtype, method):
    """Supported slopes enclose crossing intervals and retain exact branches."""
    # The three coordinates are negative, crossing zero, and positive.
    lower = torch.tensor([[-2., -1., 1.]], dtype=dtype)
    upper = torch.tensor([[-1., 2., 3.]], dtype=dtype)
    center = (lower + upper) / 2
    model = nn.LeakyReLU(negative_slope=slope)
    bounded = BoundedModule(model, center, device='cpu', bound_opts={
        'compare_crown_with_ibp': False,
        'optimize_bound_args': {'iteration': 2},
    })
    point = BoundedTensor(center, PerturbationLpNorm(x_L=lower, x_U=upper))
    torch.testing.assert_close(
        bounded(point), torch.tensor([[-1.5 * slope, 0.5, 2.]], dtype=lower.dtype))
    expected_lower = torch.tensor([[-2. * slope, -slope, 1.]], dtype=lower.dtype)
    expected_upper = torch.tensor([[-slope, 2., 3.]], dtype=lower.dtype)
    tolerance = 1e-6 if dtype == torch.float32 else 1e-12
    # Ordinary CROWN consumes saved alpha; the other methods reuse their inputs.
    reuse_method = 'CROWN' if method == 'alpha-CROWN' else method
    for inputs, current_method, reuse_alpha in (
            ((point,), method, False), (None, reuse_method, method == 'alpha-CROWN')):
        bound_lower, bound_upper = bounded.compute_bounds(
            x=inputs, method=current_method, reuse_alpha=reuse_alpha)
        assert bound_lower.dtype == bound_upper.dtype == lower.dtype
        assert torch.all(bound_lower <= expected_lower + tolerance)
        assert torch.all(bound_upper >= expected_upper - tolerance)
        # Stable coordinates are affine; the identity is affine everywhere.
        exact = [0, 1, 2] if slope == 1. or method == 'IBP' else [0, 2]
        torch.testing.assert_close(bound_lower[:, exact], expected_lower[:, exact])
        torch.testing.assert_close(bound_upper[:, exact], expected_upper[:, exact])


@pytest.mark.parametrize('slope', [-0.5, float('-inf'), float('inf'), float('nan')])
def test_leaky_relu_conversion_requires_a_supported_slope(slope):
    """Native conversion requires a finite nonnegative slope."""
    from auto_LiRPA.operators.base import OperatorCapabilityError

    with pytest.raises(OperatorCapabilityError):
        BoundedModule(nn.LeakyReLU(negative_slope=slope), torch.ones(1, 1), device='cpu')


def test_leaky_relu_above_unit_slope_preserves_forward_and_ibp():
    lower = torch.tensor([[-2.]])
    upper = torch.tensor([[3.]])
    center = (lower + upper) / 2
    model = BoundedModule(nn.LeakyReLU(negative_slope=2.), center, device='cpu')
    point = BoundedTensor(center, PerturbationLpNorm(x_L=lower, x_U=upper))

    torch.testing.assert_close(model(lower), torch.tensor([[-4.]]))
    bound_lower, bound_upper = model.compute_bounds(x=(point,), method='IBP')
    torch.testing.assert_close(bound_lower, torch.tensor([[-4.]]))
    torch.testing.assert_close(bound_upper, torch.tensor([[3.]]))


@pytest.mark.parametrize('method', ['forward', 'forward-optimized', 'CROWN', 'alpha-CROWN'])
def test_leaky_relu_above_unit_slope_requires_a_concave_relaxation(method):
    from auto_LiRPA.operators.base import OperatorCapabilityError

    lower = torch.tensor([[-2.]])
    upper = torch.tensor([[3.]])
    center = (lower + upper) / 2
    model = BoundedModule(nn.LeakyReLU(negative_slope=2.), center, device='cpu',
                          bound_opts={'compare_crown_with_ibp': False})
    point = BoundedTensor(center, PerturbationLpNorm(x_L=lower, x_U=upper))
    with pytest.raises(OperatorCapabilityError):
        model.compute_bounds(x=(point,), method=method)


def test_forward_propagates_distinct_inactive_affine_planes():
    from auto_LiRPA.linear_bound import LinearBound
    from auto_LiRPA.operators.relu import BoundLeakyRelu

    node = BoundLeakyRelu({'alpha': .2}, [], 0, {})
    lower, upper = torch.tensor([[-3., -2.]]), torch.tensor([[-2., -1.]])
    lw = torch.tensor([[[.1, -.2], [.3, .4]]])
    uw = -2 * lw
    x = LinearBound(lw, lower, uw, upper, lower, upper)
    result = node.bound_forward(2, x)
    for actual, expected in ((result.lw, lw), (result.uw, uw),
                             (result.lb, lower), (result.ub, upper)):
        torch.testing.assert_close(actual, .2 * expected)


if __name__ == '__main__':
    testcase = Test1DActivation()
    testcase.test_acts()
