""" Test different Perturbation classes"""
import pytest
import torch
import torch.nn as nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import (
    PerturbationL0Norm,
    PerturbationLinear,
    PerturbationLpNorm,
)
from auto_LiRPA.patches import Patches
from auto_LiRPA.utils import eyeC
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE


BATCH = 2
IN_DIM = 3
OUT_DIM = 4


class ToyModel(nn.Module):
    """Small model with two MatMuls and ReLU."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(OUT_DIM, 8)
        self.fc2 = nn.Linear(8, OUT_DIM)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class SubtractInputs(nn.Module):
    def forward(self, first, second):
        return first - second


class SumDifferentSizedInputs(nn.Module):
    def forward(self, first, second):
        return first.sum(dim=-1, keepdim=True) + 3 * second


def _bounded_box(lower, upper):
    return BoundedTensor(
        (lower + upper) / 2,
        PerturbationLpNorm(norm=torch.inf, x_L=lower, x_U=upper))


class TestPerturbation(TestCase):
    """
    Tests for:
    - PerturbationLinear
    - PerturbationLpNorm
    """
    def __init__(self, methodName='runTest', seed=1, generate=False,
                 device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName, seed, 'test_perturbation_data', generate, device=device, dtype=dtype)

    def test(self):
        device = self.default_device
        dtype = self.default_dtype

        model = ToyModel().to(device=device, dtype=dtype)

        # Prepare base input interval
        input_lb = torch.rand(BATCH, IN_DIM, device=device, dtype=dtype)
        input_ub = input_lb + torch.rand_like(input_lb)    # ensure ub > lb

        self.result = []

        # =================================================================
        # Test PerturbationLinear
        # =================================================================
        # Build A matrices
        lower_A = torch.randn(BATCH, OUT_DIM, IN_DIM, device=device, dtype=dtype)
        upper_A = lower_A + torch.rand_like(lower_A)
        # biases
        lower_b = torch.randn(BATCH, OUT_DIM, device=device, dtype=dtype)
        upper_b = lower_b + torch.rand_like(lower_b)

        # Manual concretization
        mid = ((input_lb + input_ub) / 2.0).unsqueeze(-1)   # (B, IN_DIM, 1)
        diff = ((input_ub - input_lb) / 2.0).unsqueeze(-1)   # (B, IN_DIM, 1)

        manual_L = (lower_A @ mid - torch.abs(lower_A) @ diff).squeeze(-1) + lower_b
        manual_U = (upper_A @ mid + torch.abs(upper_A) @ diff).squeeze(-1) + upper_b
        assert (manual_L < manual_U).all(), "Invalid manual bounds construction."

        ptb_linear = PerturbationLinear(
            lower_A=lower_A, upper_A=upper_A, lower_b=lower_b, upper_b=upper_b,
            input_lb=input_lb, input_ub=input_ub,
            x_L=manual_L, x_U=manual_U
        )
        bounded_x = BoundedTensor((manual_L + manual_U) / 2, ptb_linear)
        lirpa_model = BoundedModule(model, bounded_x)
        lb_linear, ub_linear = lirpa_model.compute_bounds(bounded_x, method='backward')
        assert (lb_linear <= ub_linear).all(), "Invalid bounds from PerturbationLinear."
        self.result.append((lb_linear, ub_linear))


        # =================================================================
        # Test PerturbationLpNorm
        # =================================================================
        # We directly use manual concretization here for testing
        ptb_linf = PerturbationLpNorm(x_L=manual_L, x_U=manual_U)
        bounded_x = BoundedTensor((manual_L + manual_U) / 2, ptb_linf)
        lirpa_model = BoundedModule(model, bounded_x)
        lb_linf, ub_linf = lirpa_model.compute_bounds(bounded_x, method='backward')
        assert (lb_linf <= ub_linf).all(), "Invalid bounds from PerturbationLpNorm."
        self.result.append((lb_linf, ub_linf))

        # Notice that with the same x_L and x_U, PerturbationLinear should give
        # tighter bounds than PerturbationLpNorm. This is because
        # PerturbationLinear uses additional information (A matrices and biases).
        assert (lb_linear >= lb_linf).all() and (ub_linear <= ub_linf).all(
        ), "PerturbationLinear should give tighter bounds than PerturbationLpNorm."

        self.check()


def test_sparse_linf_forward_preserves_float64_bounds():
    center = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    lower = center.clone()
    upper = center.clone()
    upper[0, 0] += 0.1
    bounded_model = BoundedModule(nn.Identity().double(), center)
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(norm=float('inf'), x_L=lower, x_U=upper),
    )

    actual_lower, actual_upper = bounded_model.compute_bounds(
        x=(bounded_input,), method='forward')

    torch.testing.assert_close(actual_lower, lower)
    torch.testing.assert_close(actual_upper, upper)


def test_l0_forward_preserves_float64_bounds():
    center = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
    bounded_model = BoundedModule(nn.Identity().double(), center)
    bounded_input = BoundedTensor(center, PerturbationL0Norm(eps=1))

    lower, upper = bounded_model.compute_bounds(
        x=(bounded_input,), method='forward')

    torch.testing.assert_close(lower, torch.zeros_like(center))
    torch.testing.assert_close(upper, torch.ones_like(center))


@pytest.mark.parametrize(
    ('method', 'expected_lower', 'expected_upper'),
    (
        ('IBP', [[-2.25, -4.5]], [[6.75, 7.5]]),
        ('CROWN', [[0.75, -4.5]], [[3.75, 7.5]]),
    ),
)
@pytest.mark.parametrize('convert', [
    pytest.param(lambda x: x.double(), id='double'),
    pytest.param(lambda x: x.type(torch.float64), id='type'),
    pytest.param(lambda x: x.type_as(torch.empty((), dtype=torch.float64)),
                 id='type-as'),
])
def test_converted_linear_perturbation_bounds(
        method, expected_lower, expected_upper, convert):
    # x = (2*z + 1, -z + 0.5), z in [-1, 2]. CROWN retains the shared z.
    matrix = torch.tensor([[[2.0], [-1.0]]], dtype=torch.float32)
    bias = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    perturbation = PerturbationLinear(
        matrix, matrix, bias, bias,
        torch.tensor([[-1.0]], dtype=torch.float32),
        torch.tensor([[2.0]], dtype=torch.float32))
    bounded_input = convert(BoundedTensor(
        (perturbation.x_L + perturbation.x_U) / 2, perturbation))
    model = nn.Linear(2, 2, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.tensor(
            [[1.0, 1.0], [1.0, -2.0]], dtype=torch.float64))
        model.bias.copy_(torch.tensor([0.25, -0.5], dtype=torch.float64))
    bounded_model = BoundedModule(model, bounded_input, device='cpu')

    for inputs in ((bounded_input,), None):
        lower, upper = bounded_model.compute_bounds(x=inputs, method=method)
        torch.testing.assert_close(
            lower, torch.tensor(expected_lower, dtype=torch.float64))
        torch.testing.assert_close(
            upper, torch.tensor(expected_upper, dtype=torch.float64))


@pytest.mark.parametrize('convert', [
    pytest.param(lambda x: x.double(), id='double'),
    pytest.param(lambda x: x.type(torch.float64), id='type'),
    pytest.param(lambda x: x.type_as(torch.empty((), dtype=torch.float64)),
                 id='type-as'),
])
def test_converted_linear_perturbation_preserves_gradients(convert):
    matrix = torch.tensor(
        [[[2.0], [-1.0]]], dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(
        [[1.0, 0.5]], dtype=torch.float32, requires_grad=True)
    latent_lower = torch.tensor([[-1.0]], dtype=torch.float32, requires_grad=True)
    latent_upper = torch.tensor([[2.0]], dtype=torch.float32, requires_grad=True)
    perturbation = PerturbationLinear(
        matrix, matrix, bias, bias, latent_lower, latent_upper)
    bounded_input = convert(BoundedTensor(
        (perturbation.x_L + perturbation.x_U) / 2, perturbation))
    coefficients = torch.tensor([[[1.0, -2.0]]], dtype=torch.float64)

    upper = bounded_input.ptb.concretize(bounded_input, coefficients, sign=1)

    # x[0] - 2*x[1] = 4*z, with the maximum attained at z = 2.
    torch.testing.assert_close(upper, torch.tensor([[8.0]], dtype=torch.float64))
    upper.sum().backward()
    torch.testing.assert_close(
        matrix.grad, torch.tensor([[[2.0], [-4.0]]], dtype=torch.float32))
    torch.testing.assert_close(
        bias.grad, torch.tensor([[1.0, -2.0]], dtype=torch.float32))
    torch.testing.assert_close(
        latent_lower.grad, torch.tensor([[0.0]], dtype=torch.float32))
    torch.testing.assert_close(
        latent_upper.grad, torch.tensor([[4.0]], dtype=torch.float32))


@pytest.mark.parametrize('method', ['IBP', 'forward', 'CROWN'])
@pytest.mark.parametrize('convert', [
    pytest.param(lambda x: x.type(torch.float64), id='type'),
    pytest.param(lambda x: x.type_as(torch.empty((), dtype=torch.float64)),
                 id='type-as'),
])
def test_cast_input_preserves_box_bounds_on_repeated_calls(method, convert):
    """Converted boxes give [0,2] bounds on fresh and reused requests."""
    center = torch.tensor([[1.]], dtype=torch.float32)
    bounded_input = convert(BoundedTensor(
        center, PerturbationLpNorm(x_L=center - 1., x_U=center + 1.)))
    bounded_model = BoundedModule(
        nn.Identity(), torch.zeros(1, 1, dtype=torch.float64), device='cpu')

    for inputs in ((bounded_input,), None, (bounded_input,)):
        lower, upper = bounded_model.compute_bounds(x=inputs, method=method)
        torch.testing.assert_close(lower, torch.tensor([[0.]], dtype=torch.float64))
        torch.testing.assert_close(upper, torch.tensor([[2.]], dtype=torch.float64))


def test_forward_concretization_uses_each_input_root_coefficients():
    first_lower = torch.tensor([[1.0]])
    first_upper = torch.tensor([[2.0]])
    second_lower = torch.tensor([[3.0]])
    second_upper = torch.tensor([[5.0]])
    bounded_model = BoundedModule(
        SubtractInputs(),
        ((first_lower + first_upper) / 2,
         (second_lower + second_upper) / 2),
        device='cpu')

    lower, upper = bounded_model.compute_bounds(
        x=(_bounded_box(first_lower, first_upper),
           _bounded_box(second_lower, second_upper)),
        method='forward')

    torch.testing.assert_close(lower, torch.tensor([[-4.0]]))
    torch.testing.assert_close(upper, torch.tensor([[-1.0]]))


def test_forward_concretization_slices_different_sized_input_roots():
    first_lower = torch.tensor([[1.0, -1.0]])
    first_upper = torch.tensor([[2.0, 1.0]])
    second_lower = torch.tensor([[2.0]])
    second_upper = torch.tensor([[4.0]])
    bounded_model = BoundedModule(
        SumDifferentSizedInputs(),
        ((first_lower + first_upper) / 2,
         (second_lower + second_upper) / 2),
        device='cpu')

    lower, upper = bounded_model.compute_bounds(
        x=(_bounded_box(first_lower, first_upper),
           _bounded_box(second_lower, second_upper)),
        method='forward')

    torch.testing.assert_close(lower, torch.tensor([[6.0]]))
    torch.testing.assert_close(upper, torch.tensor([[15.0]]))


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
@pytest.mark.parametrize('representation', (
    'matrix', 'shared-matrix', 'identity',
    'dense-patches', 'sparse-patches', 'identity-patches'))
def test_finite_p_radii_follow_batch_coordinates(dtype, representation):
    """Each sample keeps its radius across coefficient layouts and spec counts."""
    for batch_size in (2, 3):
        center = torch.tensor([[1., 2.], [3., 5.], [7., 11.]], dtype=dtype)[:batch_size]
        center = center.reshape(batch_size, 1, 1, 2)
        coefficients = center.new_tensor([[1., 0.], [0., -2.], [3., 4.]])
        radii = center.new_tensor([0.125, 1., 0.5])[:batch_size]
        if representation in ('identity', 'identity-patches'):
            selected = torch.eye(2, dtype=dtype)
            if representation == 'identity':
                objective = eyeC((batch_size, 2, 2), center.device)
            else:
                objective = Patches(
                    identity=1, shape=(1, batch_size, 1, 2, 1, 1, 1),
                    output_shape=center.shape, input_shape=center.shape)
        elif representation in ('matrix', 'shared-matrix'):
            selected = coefficients
            objective = coefficients.unsqueeze(0)
            if representation == 'matrix':
                objective = objective.expand(batch_size, -1, -1)
        else:
            selected = coefficients
            weights = coefficients.reshape(3, 1, 1, 1, 1, 1, 2).expand(
                3, batch_size, 1, 1, 1, 1, 2)
            indices = None
            if representation == 'sparse-patches':
                # Sparse specs retain channel order independently of the batch.
                channels = torch.tensor([2, 0])
                indices = (channels, torch.zeros_like(channels), torch.zeros_like(channels))
                weights = weights[channels, :, 0, 0]
                selected = coefficients[channels]
            objective = Patches(
                weights, shape=weights.shape, unstable_idx=indices,
                output_shape=(batch_size, 3, 1, 1), input_shape=center.shape)

        expected_center = center.flatten(1) @ selected.T
        for norm, row_norms in ((1, [1., 2., 4.]), (2, [1., 2., 5.])):
            # The dual norms of [3,4] are 4 and 5 for L1 and L2 input balls.
            row_norms = center.new_tensor(row_norms)
            if representation in ('identity', 'identity-patches'):
                row_norms = center.new_ones(2)
            elif representation == 'sparse-patches':
                row_norms = row_norms[channels]
            for radius in (0.25, center.new_tensor(0.25), center.new_tensor([0.25]),
                           radii, radii[:, None], radii[:, None, None, None]):
                perturbation = PerturbationLpNorm(norm=norm, eps=radius)
                expected_radius = (center.new_full((batch_size, 1), 0.25)
                                   if not isinstance(radius, torch.Tensor) or radius.numel() == 1
                                   else radii[:, None])
                deviation = expected_radius * row_norms
                for sign in (-1, 1):
                    actual = perturbation.concretize(center, objective, sign=sign)
                    torch.testing.assert_close(actual, expected_center + sign * deviation)
                    assert actual.dtype == dtype


@pytest.mark.parametrize('method', ('IBP', 'CROWN', 'forward'))
@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_finite_p_bounds_reuse_each_samples_radius(method, dtype):
    """Fresh, changed, and omitted inputs retain the same per-sample L2 balls."""
    source = nn.Linear(2, 2, bias=False, dtype=dtype)
    with torch.no_grad():
        source.weight.copy_(source.weight.new_tensor([[3., 4.], [0., -2.]]))
    center = source.weight.new_tensor([[1., 2.], [3., 5.]])
    model = BoundedModule(source, center, device='cpu')
    for shift, radii in ((0., [0.125, 1.]), (0.5, [0.5, 0.25])):
        current = center + shift
        radius = center.new_tensor(radii)
        bounded = BoundedTensor(current, PerturbationLpNorm(norm=2, eps=radius))
        mean = current @ source.weight.T
        deviation = radius[:, None] * center.new_tensor([5., 2.])
        for inputs in ((bounded,), None):
            lower, upper = model.compute_bounds(x=inputs, method=method)
            torch.testing.assert_close(lower, mean - deviation)
            torch.testing.assert_close(upper, mean + deviation)


def test_finite_p_radius_preserves_tensor_dtype_and_gradients():
    """Batched FP64 radii retain promotion and gradients with FP32 coefficients."""
    center = torch.zeros(2, 2, dtype=torch.float32)
    coefficients = torch.tensor([[[3., 4.], [0., -2.]]], dtype=torch.float32)
    radius = torch.tensor([[0.125], [1.]], dtype=torch.float64, requires_grad=True)
    perturbation = PerturbationLpNorm(norm=2, eps=radius)
    upper = perturbation.concretize(center, coefficients, sign=1)
    torch.testing.assert_close(upper, radius * radius.new_tensor([5., 2.]))
    gradient, = torch.autograd.grad(upper.sum(), radius)
    torch.testing.assert_close(gradient, torch.full_like(radius, 7.))


@pytest.mark.parametrize('shape', ((1, 2), (2, 2), (3, 1)))
def test_finite_p_radius_requires_one_value_per_sample(shape):
    """Radius tensors identify one ball per batch row rather than per feature."""
    center = torch.zeros(2, 2)
    perturbation = PerturbationLpNorm(norm=2, eps=torch.ones(shape))
    with pytest.raises(ValueError):
        perturbation.concretize(center, torch.eye(2).expand(2, -1, -1))


@pytest.mark.parametrize('norm', [2, torch.inf])
def test_concretize_detaches_a_requires_grad_center_without_autograd(norm):
    """A center that requires grad is detached only when autograd is off."""
    torch.manual_seed(0)
    weight = torch.nn.Parameter(torch.randn(4, 6, dtype=torch.float64))
    A = torch.randn(3, 5, 24, dtype=torch.float64).transpose(0, 1)  # batch 5, 3 specs
    ptb = PerturbationLpNorm(norm=norm, eps=.1)
    center_requires_grad = []
    concretize_matrix = ptb.concretize_matrix

    def record_center(x, *args, **kwargs):
        center_requires_grad.append(x.requires_grad)
        return concretize_matrix(x, *args, **kwargs)

    ptb.concretize_matrix = record_center
    plain = weight.detach().reshape(1, 24, 1)
    deviation = A.norm(1 if norm == torch.inf else 2, dim=-1) * .1
    nominal = (A @ plain).squeeze(-1)
    with torch.no_grad():
        center = weight.unsqueeze(0)  # a view of a trainable weight
        assert center.requires_grad
        ptb.init(center)
        lower = ptb.concretize(center, A, sign=-1)
        upper = ptb.concretize(center, A, sign=+1)
    assert center_requires_grad == [False, False]
    torch.testing.assert_close(lower, nominal - deviation)
    torch.testing.assert_close(upper, nominal + deviation)

    # With autograd on, the center keeps its gradient path to the weight.
    center = weight.unsqueeze(0)
    ptb.init(center)
    upper = ptb.concretize(center, A, sign=+1)
    assert center_requires_grad[-1]
    upper.sum().backward()
    torch.testing.assert_close(
        weight.grad, A.sum((0, 1)).reshape(4, 6))


if __name__ == '__main__':
    testcase = TestPerturbation(generate=False)
    testcase.test()
