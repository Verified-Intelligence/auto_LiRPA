# pylint: disable=wrong-import-position
"""Test Jacobian bounds."""
import sys
import torch
import torch.nn as nn

sys.path.append('../examples/vision')
from jacobian import compute_jacobians
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.utils import Flatten
from auto_LiRPA.jacobian import JacobianOP
from auto_LiRPA.perturbations import PerturbationLpNorm
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE


class TestJacobian(TestCase):
    def __init__(self, methodName='runTest', generate=False,
                 device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(
            methodName, seed=1, ref_name='jacobian_test_data',
            generate=generate,
            device=device, dtype=dtype)

    def test(self):
        in_dim, linear_size = 8, 100
        model = nn.Sequential(
            Flatten(),
            nn.Linear(3*in_dim**2, linear_size),
            nn.ReLU(),
            nn.Linear(linear_size, linear_size),
            nn.Tanh(),
            nn.Linear(linear_size, linear_size),
            nn.Sigmoid(),
            nn.Linear(linear_size, 10),
        )
        model = model.to(device=self.default_device, dtype=self.default_dtype)
        x0 = torch.randn(1, 3, in_dim, in_dim,
                         device=self.default_device, dtype=self.default_dtype)
        self.result = compute_jacobians(model, x0)
        self.check()

    def test_concat_jacobian(self):
        '''
        Test JacobianOP with Concat operation. This needs some special handling
        in auto_LiRPA to make it work properly. (See parse_graph.py for details.)
        '''
        class ConcatModule(nn.Module):
            def forward(self, x):
                return JacobianOP.apply(torch.cat([x, x], dim=1), x)
        concatmodel = ConcatModule().to(device=self.default_device, dtype=self.default_dtype)
        x0 = torch.randn(1, 5, device=self.default_device, dtype=self.default_dtype)
        BoundedModule(concatmodel, x0)
        print('Concat JacobianOP test passed.')


def test_jacobian_placeholder_preserves_output_dtype():
    value = torch.tensor([[1.0]], dtype=torch.float64)
    variable = torch.tensor([[0.5]], dtype=torch.float64)

    placeholder = JacobianOP.apply(value, variable)

    assert placeholder.dtype == value.dtype


def test_float64_jacobian_bounds_preserve_dtype():
    class SquareJacobian(nn.Module):
        def forward(self, x):
            return JacobianOP.apply(x * x, x)

    center = torch.tensor([[0.5]], dtype=torch.float64)
    bounded_model = BoundedModule(SquareJacobian(), center)
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(norm=float('inf'), eps=0.1),
    )

    lower, upper = bounded_model.compute_bounds(
        x=(bounded_input,), method='CROWN')

    assert lower.dtype == torch.float64
    assert upper.dtype == torch.float64
    assert torch.allclose(lower, torch.tensor([[[0.8]]], dtype=torch.float64))
    assert torch.allclose(upper, torch.tensor([[[1.2]]], dtype=torch.float64))


def test_relu_jacobian_crown_batch_matches_single():
    """CROWN bounds through BoundReluGrad must not mix batch elements.

    The gradient at a ReluGrad node has shape (batch, 1, hidden) while the
    pre-activation bounds have shape (batch, hidden). bound_backward must
    align them, otherwise bounds for a batch of boxes are unsound.
    """
    class GradDotX(nn.Module):
        def __init__(self):
            super().__init__()
            self.v = nn.Sequential(
                nn.Linear(2, 16), nn.ReLU(),
                nn.Linear(16, 16), nn.ReLU(),
                nn.Linear(16, 1))

        def forward(self, x):
            x = x.clone().requires_grad_(True)
            dv_dx = JacobianOP.apply(self.v(x), x).squeeze(1)
            return torch.sum(dv_dx * x, dim=1, keepdim=True)

    torch.manual_seed(0)
    model = GradDotX().to(torch.float64)
    centers = torch.tensor(
        [[1.0, 2.0], [-3.0, 0.5], [0.3, -4.0]], dtype=torch.float64)
    half = 0.01
    bounded_model = BoundedModule(model, torch.zeros(1, 2, dtype=torch.float64))

    def bounds(c):
        x = BoundedTensor(c, PerturbationLpNorm(x_L=c - half, x_U=c + half))
        lb, ub = bounded_model.compute_bounds(x=(x,), method='CROWN')
        return lb.flatten(), ub.flatten()

    batch_lb, batch_ub = bounds(centers)
    for k in range(len(centers)):
        single_lb, single_ub = bounds(centers[k:k + 1])
        assert torch.allclose(batch_lb[k], single_lb[0])
        assert torch.allclose(batch_ub[k], single_ub[0])

        pts = centers[k] + (torch.rand(1000, 2, dtype=torch.float64) * 2 - 1) * half
        pts.requires_grad_(True)
        grad, = torch.autograd.grad(model.v(pts).sum(), pts)
        values = (grad * pts).sum(dim=1)
        assert batch_lb[k] <= values.min() + 1e-8
        assert batch_ub[k] >= values.max() - 1e-8


if __name__ == '__main__':
    # Change to generate=True when genearting reference results
    testcase = TestJacobian(generate=False)
    testcase.setUp()
    testcase.test()
