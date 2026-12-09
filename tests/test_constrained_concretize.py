"""Tests for box and linearly constrained concretization."""
import pytest
import torch
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.concretize_func import (
    constraints_solving,
    sort_out_constr_batches,
)
from auto_LiRPA.perturbations import PerturbationLpNorm
from auto_LiRPA.utils import eyeC

from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE

class ConstrainedConcretizeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = torch.tensor([[1., -1.], [2., -1.]])
        self.w2 = torch.tensor([[1., -1.]])

    def forward(self, x):
        z1 = x.matmul(self.w1.t())
        hz1 = torch.nn.functional.relu(z1)
        z2 = hz1.matmul(self.w2.t())
        return z2

class TestConstrainedConcretize(TestCase):
    def __init__(self, methodName='runTest', generate=False, device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName, 1, "test_constrained_concretize", generate, device=device, dtype=dtype)

    def test(self):
        model = ConstrainedConcretizeModel().to(self.default_device).to(self.default_dtype)
        # Input x.
        x = torch.tensor([[1., 1.]], dtype=self.default_dtype, device=self.default_device)
        # Lower and upper bounds of x.
        lower = torch.tensor([[-1., -2.]], dtype=self.default_dtype, device=self.default_device)
        upper = torch.tensor([[2., 1.]], dtype=self.default_dtype, device=self.default_device)

        # Wrap model with auto_LiRPA for bound computation.
        # The second parameter is for constructing the trace of the computational graph,
        # and its content is not important.

        lirpa_model = BoundedModule(model, torch.empty_like(x))
        pred = lirpa_model(x)
        print(f'Model prediction: {pred.item()}')

        # Compute bounds using LiRPA using the given lower and upper bounds.
        norm = float("inf")
        ptb = PerturbationLpNorm(norm = norm, x_L=lower, x_U=upper)
        bounded_x = BoundedTensor(x, ptb)

        # Compute bounds.
        lb, ub = lirpa_model.compute_bounds(x=(bounded_x,), method='CROWN')
        print(f'CROWN bounds: lower={lb.item()}, upper={ub.item()}')

        # Add a new constraint of :
        #    1*x_0 + 1*x_1 + 2 <= 0
        constraint_a = torch.tensor([[[1.0, 1.0]]], dtype=self.default_dtype, device=self.default_device)
        constraint_b = torch.tensor([[2.0]], dtype=self.default_dtype, device=self.default_device)
        constraints = (constraint_a, constraint_b)

        norm = float("inf")
        ptb = PerturbationLpNorm(norm = norm, x_L=lower, x_U=upper, constraints=constraints)
        bounded_x = BoundedTensor(x, ptb)
        # Compute bounds.
        constrained_lb, constrained_ub = lirpa_model.compute_bounds(x=(bounded_x,), method='CROWN')
        print(f'CROWN bounds (with constraints): lower={constrained_lb.item()}, upper={constrained_ub.item()}')

        self.result = (lb, ub, constrained_lb, constrained_ub)
        self.check()


def test_float64_constrained_crown_matches_exact_box_extrema():
    center = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    constraints = (
        torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
        torch.tensor([[2.0]], dtype=torch.float64),
    )
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(
            norm=float('inf'),
            x_L=torch.tensor([[-1.0, -2.0]], dtype=torch.float64),
            x_U=torch.tensor([[2.0, 1.0]], dtype=torch.float64),
            constraints=constraints,
        ),
    )
    bounded_model = BoundedModule(torch.nn.Identity().double(), center)

    lower, upper = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN')

    torch.testing.assert_close(
        lower, torch.tensor([[-1.0, -2.0]], dtype=torch.float64))
    torch.testing.assert_close(
        upper, torch.tensor([[0.0, -1.0]], dtype=torch.float64))


def test_mixed_input_and_constraint_dtypes_promote_constrained_crown():
    class ToDouble(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.float64)

    center = torch.tensor([[1.0, 1.0]], dtype=torch.float32)
    constraints = (
        torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
        torch.tensor([[2.0]], dtype=torch.float64),
    )
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(
            norm=float('inf'),
            x_L=torch.tensor([[-1.0, -2.0]], dtype=torch.float32),
            x_U=torch.tensor([[2.0, 1.0]], dtype=torch.float32),
            constraints=constraints,
        ),
    )
    bounded_model = BoundedModule(ToDouble(), center)

    lower, upper = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN')

    torch.testing.assert_close(
        lower, torch.tensor([[-1.0, -2.0]], dtype=torch.float64))
    torch.testing.assert_close(
        upper, torch.tensor([[0.0, -1.0]], dtype=torch.float64))


def test_cpu_eye_c_constraint_solving_promotes_operands():
    x_lower = torch.tensor(
        [[-1.0, -2.0], [-2.0, -1.0]], dtype=torch.float32)
    x_upper = torch.tensor(
        [[2.0, 1.0], [1.0, 2.0]], dtype=torch.float32)
    raw_constraints = (
        torch.tensor(
            [[[1.0, 1.0]], [[1.0, 1.0]]], dtype=torch.float64),
        torch.tensor([[2.0], [2.0]], dtype=torch.float64),
    )
    constraints, sorted_batches = sort_out_constr_batches(
        x_lower, x_upper, raw_constraints)

    lower = constraints_solving(
        x_lower,
        x_upper,
        eyeC([2, 2, 2], x_lower.device),
        constraints,
        sign=-1.0,
        sorted_out_batches=sorted_batches,
        max_chunk_size=1,
    ).squeeze(-1)
    upper = constraints_solving(
        x_lower,
        x_upper,
        eyeC([2, 2, 2], x_lower.device),
        constraints,
        sign=1.0,
        sorted_out_batches=sorted_batches,
        max_chunk_size=1,
    ).squeeze(-1)

    torch.testing.assert_close(
        lower,
        torch.tensor([[-1.0, -2.0], [-2.0, -1.0]], dtype=torch.float64),
    )
    torch.testing.assert_close(
        upper,
        torch.tensor([[0.0, -1.0], [-1.0, 0.0]], dtype=torch.float64),
    )


def test_sparse_linf_constraint_mapping_promotes_constraints_only():
    center = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    lower = center.clone()
    upper = center.clone()
    upper[0, 0] += 0.1
    constraints = (
        torch.tensor([[[1.0, 1.0, 1.0, 1.0]]], dtype=torch.float64),
        torch.tensor([[10.0]], dtype=torch.float64),
    )
    perturbation = PerturbationLpNorm(
        norm=float('inf'), x_L=lower, x_U=upper, constraints=constraints)

    linear, _, _ = perturbation.init(center, forward=True)

    assert perturbation.constraints_sparse[0].dtype == torch.float64
    assert perturbation.constraints_sparse[1].dtype == torch.float64
    assert linear.lw.dtype == torch.float32


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
@pytest.mark.parametrize(
    ('objective_kind', 'expected_lower', 'expected_upper'),
    (
        ('dense', [[-3.0, -8.0], [-1.0, -8.0]],
         [[6.0, 4.0], [8.0, 7.0]]),
        ('broadcast', [[-3.0, -8.0], [-4.0, 0.0]],
         [[6.0, 4.0], [5.0, 12.0]]),
        ('identity', [[-1.0, -2.0], [0.0, 1.0]],
         [[2.0, 1.0], [3.0, 4.0]]),
    ),
)
def test_box_concretization_extrema(dtype, objective_kind,
                                   expected_lower, expected_upper):
    lower = torch.tensor([[[-1.0, -2.0]], [[0.0, 1.0]]], dtype=dtype)
    upper = torch.tensor([[[2.0, 1.0]], [[3.0, 4.0]]], dtype=dtype)
    if objective_kind == 'identity':
        objective = eyeC([2, 2, 2], lower.device)
    else:
        objective = torch.tensor([[[2.0, -1.0], [-1.0, 3.0]]], dtype=dtype)
        if objective_kind == 'dense':
            objective = torch.cat((objective, torch.tensor(
                [[[-1.0, 2.0], [3.0, -2.0]]], dtype=dtype)))
    perturbation = PerturbationLpNorm(x_L=lower, x_U=upper)

    for sign, expected in ((-1, expected_lower), (1, expected_upper)):
        expected = torch.tensor(expected, dtype=dtype)
        torch.testing.assert_close(
            perturbation.concretize((lower + upper) / 2, objective, sign), expected)
        # The direct verifier entry retains its optional mask return.
        result, infeasible = constraints_solving(
            lower, upper, objective, None, sign, no_return_inf=True)
        torch.testing.assert_close(result.squeeze(-1), expected)
        assert infeasible is None


@pytest.mark.parametrize('entry', ('perturbation', 'dispatcher'))
@pytest.mark.parametrize('grad_enabled', (False, True))
def test_box_concretization_preserves_mixed_dtype_gradients(entry, grad_enabled):
    lower = torch.tensor([[-1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    upper = torch.tensor([[2.0, 3.0]], dtype=torch.float32, requires_grad=True)
    objective = torch.tensor(
        [[[2.0, -1.0]]], dtype=torch.float64, requires_grad=True)
    with torch.set_grad_enabled(grad_enabled):
        if entry == 'dispatcher':
            bound = constraints_solving(
                lower, upper, objective, None, use_grad=False)
        else:
            perturbation = PerturbationLpNorm(x_L=lower, x_U=upper)
            perturbation.use_grad = False
            bound = perturbation.concretize((lower + upper) / 2, objective)

    torch.testing.assert_close(
        bound.reshape(1, 1), torch.tensor([[-5.0]], dtype=torch.float64))
    assert bound.requires_grad == grad_enabled
    if grad_enabled:
        bound.sum().backward()
        torch.testing.assert_close(
            lower.grad, torch.tensor([[2.0, 0.0]], dtype=torch.float32))
        torch.testing.assert_close(
            upper.grad, torch.tensor([[0.0, -1.0]], dtype=torch.float32))
        torch.testing.assert_close(
            objective.grad, torch.tensor([[[-1.0, 3.0]]], dtype=torch.float64))


def test_box_concretization_uses_provided_center_and_radius():
    lower = torch.tensor([[-1.0, 0.0]], dtype=torch.float32, requires_grad=True)
    upper = torch.tensor([[2.0, 3.0]], dtype=torch.float32, requires_grad=True)
    center = torch.tensor([[0.5, 1.5]], dtype=torch.float32, requires_grad=True)
    radius = torch.tensor([[1.5, 1.5]], dtype=torch.float32, requires_grad=True)
    objective = torch.tensor([[[2.0, -1.0]]], dtype=torch.float64)
    bound = constraints_solving(
        lower, upper, objective, None, x0=center, epsilon=radius)

    torch.testing.assert_close(bound, torch.tensor([[[-5.0]]], dtype=torch.float64))
    bound.sum().backward()
    torch.testing.assert_close(
        center.grad, torch.tensor([[2.0, -1.0]], dtype=torch.float32))
    torch.testing.assert_close(
        radius.grad, torch.tensor([[-2.0, -1.0]], dtype=torch.float32))
    assert lower.grad is None
    assert upper.grad is None


@pytest.mark.parametrize('no_return_inf', (False, True))
def test_constraint_toggle_preserves_dtype_and_cached_bounds(no_return_inf):
    lower = torch.tensor([[-1.0, -2.0]], dtype=torch.float32)
    upper = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
    center = (lower + upper) / 2
    perturbation = PerturbationLpNorm(
        x_L=lower, x_U=upper, no_return_inf=no_return_inf,
        constraints=(torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
                     torch.tensor([[2.0]], dtype=torch.float64)))
    perturbation.init(center)
    objective = eyeC([1, 2, 2], center.device)
    box_lower = lower.double()
    box_upper = upper.double()

    for enabled in (False, True, False, True):
        perturbation.constraints_enable = enabled
        # Hybrid concretization retains naive bounds for unselected objectives.
        perturbation.add_objective_indices(torch.tensor([[0]]))
        perturbation.add_aux_bounds(box_lower.clone(), box_upper.clone())
        actual_lower = perturbation.concretize(center, objective, sign=-1)
        actual_upper = perturbation.concretize(center, objective, sign=1)
        expected_upper = (torch.tensor([[0.0, 1.0]], dtype=torch.float64)
                          if enabled else box_upper)
        torch.testing.assert_close(actual_lower, box_lower)
        torch.testing.assert_close(actual_upper, expected_upper)


@pytest.mark.parametrize('constraints_kind', ('none', 'empty', 'disabled'))
def test_box_dispatch_ignores_constraint_only_selection(constraints_kind):
    lower = torch.tensor([[-1.0, -2.0]], dtype=torch.float32)
    upper = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
    if constraints_kind == 'none':
        constraints = None
    elif constraints_kind == 'empty':
        constraints = (torch.empty(1, 0, 2, dtype=torch.float64),
                       torch.empty(1, 0, dtype=torch.float64))
    else:
        constraints = (torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
                       torch.tensor([[0.0]], dtype=torch.float64))
    objective = eyeC([1, 2, 2], lower.device)

    bound, infeasible = constraints_solving(
        lower, upper, objective, constraints, sign=1,
        constraints_enable=False, no_return_inf=True,
        objective_indices=torch.tensor([[0]]),
        aux_bounds=torch.tensor([[0.0, 0.0]], dtype=torch.float64))

    dtype = torch.float32 if constraints is None else torch.float64
    torch.testing.assert_close(bound.squeeze(-1), upper.to(dtype=dtype))
    assert infeasible is None
    perturbation = PerturbationLpNorm(x_L=lower, x_U=upper)
    torch.testing.assert_close(
        perturbation.concretize(
            (lower + upper) / 2, objective, sign=1, constraints=constraints),
        upper.to(dtype=dtype))


@pytest.mark.parametrize('policy', ('empty', 'disabled'))
def test_box_dispatch_preserves_integer_endpoint_with_mixed_dtypes(policy):
    lower = torch.tensor([[2051]], dtype=torch.int32)
    upper = torch.tensor([[2055]], dtype=torch.int32)
    objective = torch.ones(1, 1, 1, dtype=torch.float32)
    constraints_enable = policy == 'empty'
    count = 0 if constraints_enable else 1
    constraints = (torch.ones(1, count, 1, dtype=torch.float16),
                   torch.zeros(1, count, dtype=torch.float16))
    perturbation = PerturbationLpNorm(x_L=lower, x_U=upper)
    perturbation.constraints_enable = constraints_enable

    # The lower endpoint is exact in the promoted FP32 dtype.
    expected = torch.tensor([[2051.0]], dtype=torch.float32)
    torch.testing.assert_close(
        perturbation.concretize(
            (lower + upper) / 2, objective, sign=-1, constraints=constraints),
        expected, rtol=0, atol=0)
    torch.testing.assert_close(
        constraints_solving(
            lower, upper, objective, constraints, sign=-1,
            constraints_enable=constraints_enable).squeeze(-1),
        expected, rtol=0, atol=0)


@pytest.mark.parametrize('no_return_inf', (False, True))
def test_constrained_batch_selection_and_infeasibility(no_return_inf):
    lower = torch.zeros(3, 1, dtype=torch.float64)
    upper = torch.full_like(lower, 2.0)
    # x <= 3 covers batch 0; x <= 1 clips batch 1; x <= -1 excludes batch 2.
    # Retain infeasible batches so the solver exercises both return policies.
    constraints, sorted_batches = sort_out_constr_batches(
        lower, upper,
        (torch.ones(3, 1, 1, dtype=torch.float64),
         torch.tensor([[-3.0], [-1.0], [1.0]], dtype=torch.float64)))
    objective = torch.tensor([[[1.0], [-1.0], [2.0]]], dtype=torch.float64)
    objective_indices = torch.tensor([[2], [0], [1]])
    for sign in (-1, 1):
        box_row = [0.0, -2.0, 0.0] if sign == -1 else [2.0, 0.0, 4.0]
        naive = torch.tensor([box_row] * 3, dtype=torch.float64)
        expected = naive.clone()
        if sign == 1:
            expected[1, 0] = 1.0
        if not no_return_inf:
            expected[2, 1] = torch.inf if sign == -1 else -torch.inf
        for cached_bounds in (None, naive.clone()):
            result = constraints_solving(
                lower, upper, objective, constraints, sign,
                sorted_out_batches=sorted_batches,
                objective_indices=objective_indices,
                no_return_inf=no_return_inf, max_chunk_size=1,
                aux_bounds=cached_bounds)
            if no_return_inf:
                result, infeasible = result
                torch.testing.assert_close(
                    infeasible, torch.tensor([False, False, True]))
            torch.testing.assert_close(result.squeeze(-1), expected)


@pytest.mark.parametrize('use_grad', (False, True))
def test_constrained_concretization_controls_gradient_mode(use_grad):
    lower = torch.tensor([[0.0]], dtype=torch.float64)
    upper = torch.tensor([[2.0]], dtype=torch.float64)
    objective = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
    constraints, _ = sort_out_constr_batches(
        lower, upper,
        (torch.tensor([[[1.0]]], dtype=torch.float64),
         torch.tensor([[-1.0]], dtype=torch.float64)))

    bound = constraints_solving(
        lower, upper, objective, constraints, sign=1,
        use_grad=use_grad)

    torch.testing.assert_close(bound, torch.tensor([[[1.0]]], dtype=torch.float64))
    assert bound.requires_grad == use_grad
    if use_grad:
        bound.sum().backward()
        torch.testing.assert_close(objective.grad, torch.ones_like(objective))


@pytest.mark.parametrize('method', ('IBP', 'forward', 'CROWN'))
def test_sparse_box_bounds_with_input_reuse(method):
    lower = torch.tensor([[1.0, 2.0, 3.0, 4.0],
                          [2.0, 3.0, 4.0, 5.0]], dtype=torch.float64)
    upper = lower.clone()
    upper[:, 0] = torch.tensor([2.0, 4.0], dtype=torch.float64)
    center = (lower + upper) / 2
    model = torch.nn.Linear(4, 2, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.tensor(
            [[2.0, -1.0, 0.0, 1.0], [-1.0, 0.0, 1.0, -2.0]],
            dtype=torch.float64))
        model.bias.copy_(torch.tensor([0.5, -0.5], dtype=torch.float64))
    bounded_model = BoundedModule(model, center, device='cpu')
    bounded_input = BoundedTensor(
        center, PerturbationLpNorm(x_L=lower, x_U=upper))

    for inputs in ((bounded_input,), None):
        actual_lower, actual_upper = bounded_model.compute_bounds(x=inputs, method=method)
        torch.testing.assert_close(actual_lower, torch.tensor(
            [[4.5, -7.5], [6.5, -10.5]], dtype=torch.float64))
        torch.testing.assert_close(actual_upper, torch.tensor(
            [[6.5, -6.5], [10.5, -8.5]], dtype=torch.float64))


if __name__ == '__main__':
    testcase = TestConstrainedConcretize(generate=True)
    testcase.setUp()
    testcase.test()
