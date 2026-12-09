"""Test bounds for gather/index_select operators."""

import pytest
import torch
from torch import nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.operators.base import OperatorCapabilityError
from auto_LiRPA.perturbations import PerturbationLpNorm
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE


class IndexSelectModel(nn.Module):
    def __init__(self, axis, indices):
        super().__init__()
        self.axis = axis
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        return torch.index_select(x, self.axis, self.indices)


class RuntimeGatherModel(nn.Module):
    def __init__(self, elementwise):
        super().__init__()
        self.elementwise = elementwise

    def forward(self, x, indices):
        x = x + 1
        if self.elementwise:
            return torch.gather(x, 1, indices)
        return torch.index_select(x, 1, indices)


@pytest.mark.parametrize('method', ('IBP', 'forward', 'CROWN'))
@pytest.mark.parametrize('elementwise', (False, True),
                         ids=('index_select', 'gather'))
def test_gather_requires_fixed_runtime_indices(method, elementwise):
    """Data bounds follow fixed indices; uncertain runtime indices are rejected."""
    lower = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    upper = lower + 1
    x = (lower + upper) / 2
    indices = (torch.tensor([[0, 2], [2, 0]]) if elementwise
               else torch.tensor([0, 2]))
    model = BoundedModule(
        RuntimeGatherModel(elementwise), (x, indices), device='cpu')
    bounded_x = BoundedTensor(
        x, PerturbationLpNorm(x_L=lower, x_U=upper))
    expected_lower = (torch.tensor([[2., 4.], [7., 5.]]) if elementwise
                      else torch.tensor([[2., 4.], [5., 7.]]))
    expected_upper = expected_lower + 1
    lb, ub = model.compute_bounds(x=(bounded_x, indices), method=method)
    torch.testing.assert_close(lb, expected_lower)
    torch.testing.assert_close(ub, expected_upper)

    # The nominal indices stay valid, while their input domain permits other
    # feature selections. Binding supplies the perturbation after conversion.
    bounded_indices = BoundedTensor(
        indices, PerturbationLpNorm(
            x_L=torch.zeros_like(indices), x_U=torch.full_like(indices, 2)))
    with pytest.raises(OperatorCapabilityError, match='fixed indices'):
        model.compute_bounds(x=(bounded_x, bounded_indices), method=method)
    with pytest.raises(OperatorCapabilityError, match='fixed indices'):
        model.compute_bounds(method=method)

    # A target upstream of the gather still has valid data bounds.
    data_target = model[model.output_name[0]].inputs[0].name
    lb, ub = model.compute_bounds(
        method=method, final_node_name=data_target)
    torch.testing.assert_close(lb, lower + 1)
    torch.testing.assert_close(ub, upper + 1)

    # Rebinding fixed indices restores the supported computation.
    lb, ub = model.compute_bounds(x=(bounded_x, indices), method=method)
    torch.testing.assert_close(lb, expected_lower)
    torch.testing.assert_close(ub, expected_upper)


class TestGather(TestCase):
    def __init__(self, methodName='runTest', generate=False,
                 device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(
            methodName, seed=1,
            generate=generate, device=device, dtype=dtype)

    def _run_index_select_case(
            self, axis, indices, x_l, x_u, expected_lb, expected_ub):
        x_l = x_l.to(device=self.default_device, dtype=self.default_dtype)
        x_u = x_u.to(device=self.default_device, dtype=self.default_dtype)
        expected_lb = expected_lb.to(
            device=self.default_device, dtype=self.default_dtype)
        expected_ub = expected_ub.to(
            device=self.default_device, dtype=self.default_dtype)
        x = (x_l + x_u) / 2

        for method in ("IBP", "forward", "backward", "CROWN"):
            model = IndexSelectModel(axis, indices).to(
                device=self.default_device)
            lirpa_model = BoundedModule(model, x, device=self.default_device)
            bounded_x = BoundedTensor(
                x, PerturbationLpNorm(norm=float("inf"), x_L=x_l, x_U=x_u))

            lb, ub = lirpa_model.compute_bounds(
                x=(bounded_x,), method=method)

            self.assertEqual(lb, expected_lb)
            self.assertEqual(ub, expected_ub)

    def test(self):
        # The gather bound should follow the selected input intervals, including
        # repeated indices.
        self._run_index_select_case(
            axis=1,
            indices=[2, 0, 2, 1],
            x_l=torch.tensor([[0.8, -2.3, 2.5, 0.2],
                              [-1.0, 0.1, 1.5, 2.0]]),
            x_u=torch.tensor([[1.2, -1.7, 3.5, 0.8],
                              [-0.5, 0.4, 2.5, 3.0]]),
            expected_lb=torch.tensor([[2.5, 0.8, 2.5, -2.3],
                                      [1.5, -1.0, 1.5, 0.1]]),
            expected_ub=torch.tensor([[3.5, 1.2, 3.5, -1.7],
                                      [2.5, -0.5, 2.5, 0.4]]))


if __name__ == '__main__':
    testcase = TestGather(generate=False)
    testcase.setUp()
    testcase.test()
