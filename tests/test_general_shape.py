""" Test inputs of general shapes (especially for matmul)"""
import pytest
import torch
import torch.nn as nn
import numpy as np

from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
from auto_LiRPA.operators import BoundConstant, BoundInput, BoundMatMul, BoundMul, BoundTile
from auto_LiRPA.operators.base import OperatorCapabilityError
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE

BATCH_SIZE = 2


@pytest.mark.parametrize('method', ['IBP', 'CROWN', 'forward'])
def test_chunk_bounds_preserve_integer_shape_arithmetic(method):
    """Chunk partitions coordinates exactly through export and graph optimization."""
    class ChunkModel(nn.Module):
        def forward(self, x):
            left, right = x.chunk(2, dim=1)
            return left - right

    center = torch.tensor([[1., 2., 4., 6.], [-2., 1., 3., 5.]])
    bounded_model = BoundedModule(ChunkModel(), center, device='cpu')
    expected = torch.tensor([[-3., -4.], [-5., -4.]])
    torch.testing.assert_close(bounded_model(center), expected)
    bounded_x = BoundedTensor(
        center, PerturbationLpNorm(norm=torch.inf, eps=0.5))

    lower, upper = bounded_model.compute_bounds(x=(bounded_x,), method=method)

    # Each difference uses two independent coordinates with radius 0.5.
    torch.testing.assert_close(lower, expected - 1.0)
    torch.testing.assert_close(upper, expected + 1.0)


_SHAPE_OPS = {
    # (rearrange a [batch, 4] activation, map the product back to [batch, 4])
    'unsqueeze': (lambda a: a.unsqueeze(1), lambda p: p.squeeze(1)),
    'squeeze': (lambda a: a.unsqueeze(1).unsqueeze(1).squeeze(1),
                lambda p: p.squeeze(1)),
    'reshape': (lambda a: a.reshape(-1, 2, 2), lambda p: p.reshape(-1, 4)),
    'flatten': (lambda a: a.reshape(-1, 2, 2).flatten(1), lambda p: p),
    'expand': (lambda a: a.unsqueeze(1).expand(-1, 2, -1),
               lambda p: p.sum(1) / 2),
}


@pytest.mark.parametrize('op', list(_SHAPE_OPS))
def test_shape_ops_reuse_input_bounds_for_products(op):
    """A product of two perturbed values needs bounds of both operands.

    When an operand is a rearranged ReLU output, its bounds are the ReLU's
    bounds rearranged. A separate CROWN pass through the ReLU relaxation would
    give a negative lower bound for unstable neurons and loosen the product.
    """
    rearrange, restore = _SHAPE_OPS[op]

    class Product(nn.Module):
        def __init__(self, shaped):
            super().__init__()
            self.shaped = shaped
            self.left = nn.Linear(3, 4, dtype=torch.float64)
            self.right = nn.Linear(3, 4, dtype=torch.float64)

        def forward(self, x):
            a, b = torch.relu(self.left(x)), torch.relu(self.right(x))
            if not self.shaped:
                return a * b
            return restore(rearrange(a) * rearrange(b))

    torch.manual_seed(0)
    direct, shaped = Product(False), Product(True)
    shaped.load_state_dict(direct.state_dict())
    x = torch.randn(2, 3, dtype=torch.float64)
    bounds = {}
    for name, model in (('direct', direct), ('shaped', shaped)):
        bounded = BoundedModule(model, x, device='cpu')
        bounds[name] = bounded.compute_bounds(
            x=(BoundedTensor(x, PerturbationLpNorm(eps=.5)),), method='CROWN')
    torch.testing.assert_close(bounds['shaped'][0], bounds['direct'][0])
    torch.testing.assert_close(bounds['shaped'][1], bounds['direct'][1])
    samples = direct(x + (torch.rand(2000, *x.shape, dtype=x.dtype) * 2 - 1) * .5)
    assert (bounds['shaped'][0] <= samples.min(0).values + 1e-12).all()
    assert (bounds['shaped'][1] >= samples.max(0).values - 1e-12).all()


@pytest.mark.parametrize('op', list(_SHAPE_OPS))
def test_shape_ops_keep_a_requested_intermediate_A(op):
    """A requested A of a rearranged operand is still recorded.

    A is recorded only by a backward pass from the node, so reusing the input
    bounds must not skip that pass when the node's A is requested.
    """
    rearrange, restore = _SHAPE_OPS[op]

    class Product(nn.Module):
        def __init__(self):
            super().__init__()
            self.left = nn.Linear(3, 4, dtype=torch.float64)
            self.right = nn.Linear(3, 4, dtype=torch.float64)

        def operand(self, x):
            return rearrange(torch.relu(self.left(x)))

        def forward(self, x):
            return restore(self.operand(x) * rearrange(torch.relu(self.right(x))))

    torch.manual_seed(0)
    model = Product()
    x = torch.randn(2, 3, dtype=torch.float64)
    bounded = BoundedModule(model, x, device='cpu')
    # The product of the two perturbed operands (expand also exports a
    # constant Mul for its shape).
    product = next(n for n in bounded.nodes() if isinstance(n, BoundMul)
                   and all(i.perturbed for i in n.inputs))
    operand, root = product.inputs[0].name, bounded.input_name[0]
    _, _, A_dict = bounded.compute_bounds(
        x=(BoundedTensor(x, PerturbationLpNorm(eps=.5)),), method='CROWN',
        return_A=True, needed_A_dict={operand: [root]})

    # The linear bounds enclose the operand at sampled inputs.
    A = A_dict[operand][root]
    samples = x + (torch.rand(2000, *x.shape, dtype=x.dtype) * 2 - 1) * .5
    values = model.operand(samples.reshape(-1, 3)).reshape(2000, 2, -1)
    lower = (torch.einsum('boi,sbi->sbo', A['lA'].reshape(2, values.shape[-1], 3), samples)
             + A['lbias'].reshape(2, -1))
    upper = (torch.einsum('boi,sbi->sbo', A['uA'].reshape(2, values.shape[-1], 3), samples)
             + A['ubias'].reshape(2, -1))
    assert (lower <= values + 1e-12).all()
    assert (upper >= values - 1e-12).all()


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
@pytest.mark.parametrize('method,bound_lower,bound_upper', (
    ('IBP', True, True), ('forward', True, True),
    ('CROWN', True, True), ('CROWN', True, False), ('CROWN', False, True)))
@pytest.mark.parametrize('input_shape,repeats,coefficients,expected_A', (
    pytest.param(
        (2,), (1, 2),
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[1, 0], [0, 1], [1, 0], [0, 1]], id='vector'),
    pytest.param(
        (2, 2), (1, 2, 2),
        [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
         [1, -2, 3, -4, -5, 6, -7, 8, 9, -10, 11, -12, -13, 14, -15, 16]],
        [[24, 28, 40, 44], [24, -28, -40, 44]], id='multiple-feature-axes')))
def test_tile_bounds_sum_repeated_blocks(
        dtype, method, bound_lower, bound_upper,
        input_shape, repeats, coefficients, expected_A):
    """Whole-block repeats preserve exact affine bounds and input coefficients."""
    class RepeatModel(nn.Module):
        def forward(self, x):
            return x.repeat(repeats).flatten(1)

    expected_A = torch.tensor(expected_A, dtype=dtype)
    values = torch.arange(1, expected_A.shape[1] + 1, dtype=dtype).reshape(input_shape)
    lower = torch.stack((values, -values))
    upper = lower + 1
    center = (lower + upper) / 2
    bounded_input = BoundedTensor(
        center, PerturbationLpNorm(x_L=lower, x_U=upper))
    model = BoundedModule(
        RepeatModel(), center, device='cpu',
        bound_opts={'compare_crown_with_ibp': False})
    C = torch.tensor(coefficients, dtype=dtype).expand(2, -1, -1)

    # Repeated copies of each input coordinate have same-sign weights here,
    # so IBP and affine propagation both attain the exact input-box extrema.
    positive, negative = expected_A.clamp(min=0).T, expected_A.clamp(max=0).T
    expected_lower = lower.flatten(1) @ positive + upper.flatten(1) @ negative
    expected_upper = upper.flatten(1) @ positive + lower.flatten(1) @ negative
    # Compare the concrete output under the same specifications as the bounds.
    concrete = torch.bmm(C, model(center).unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(concrete, center.flatten(1) @ expected_A.T)

    for inputs in ((bounded_input,), None):
        result = model.compute_bounds(
            x=inputs, C=C, method=method, return_A=(method == 'CROWN'),
            bound_lower=bound_lower, bound_upper=bound_upper)
        for actual, expected, enabled in zip(
                result[:2], (expected_lower, expected_upper), (bound_lower, bound_upper)):
            if enabled:
                torch.testing.assert_close(actual, expected)
            else:
                assert actual is None
        if method == 'CROWN':
            entry = result[2][model.output_name[0]][model.input_name[0]]
            expected_coefficients = expected_A.reshape(
                1, expected_A.shape[0], *input_shape).expand(2, -1, *input_shape)
            for key, enabled in (('lA', bound_lower), ('uA', bound_upper)):
                if enabled:
                    torch.testing.assert_close(entry[key], expected_coefficients)
                else:
                    assert entry[key] is None


@pytest.mark.parametrize('repeats', ((2, 1), (1, 0)))
def test_tile_backward_requires_positive_batch_preserving_repeats(repeats):
    """Tile's dense CROWN layout keeps one batch row and positive feature sizes."""
    data = BoundInput('input', torch.ones(1, 2))
    repeat_node = BoundConstant(attr={'value': torch.tensor(repeats)})
    node = BoundTile(inputs=[data, repeat_node])
    # Graph conversion assigns the names used by capability diagnostics.
    data.name, repeat_node.name, node.name = 'input', 'repeats', 'tile'
    with pytest.raises(OperatorCapabilityError):
        node.bound_backward(torch.ones(1, 1, 4), None, data, repeat_node)


class GeneralShapeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(3, 4))
        self.weight_2 = nn.Parameter(torch.randn(4, 3))
        self.weight_3 = nn.Parameter(torch.randn(3, 4))
        self.weight_4 = nn.Parameter(torch.randn(4, 4, 3))
        self.weight_5 = nn.Parameter(torch.randn(6, 3, 4))
        self.weight_6 = nn.Parameter(torch.randn(3, 5))
        self.relu = nn.ReLU()
        
    def forward(self, x, w):
        # Basic MatMul (B, 3) @ (3, 4) -> (B, 4)
        y1 = x.matmul(self.weight_1)

        # BoundUnsqueeze and BoundTile
        y2 = self.relu(y1)
        y2 = y2.unsqueeze(1).repeat(1, 5, 1)   # (B, 5, 4)
        y2 = y2.matmul(self.weight_2)   # (B, 5, 4) @ (4, 3) -> (B, 5, 3)

        # More dimensions on x
        y3 = self.relu(y2)
        y3 = y3.unsqueeze(1).repeat(1, 4, 1, 1)     # (B, 4, 5, 3)
        y3 = y3.matmul(self.weight_3)   # (B, 4, 5, 3) @ (3, 4) -> (B, 4, 5, 4)

        # More dimensions on weight
        y4 = self.relu(y3)
        y4 = y4.matmul(self.weight_4)   # (B, 4, 5, 4) @ (4, 4, 3) -> (B, 4, 5, 3)

        # Automatically broadcast x
        y5 = self.relu(y4)
        y5 = y5.unsqueeze(2)   # (B, 4, 1, 5, 3)
        y5 = y5.matmul(self.weight_5)   # (B, 4, 1, 5, 3) @ (6, 3, 4) -> (B, 4, 6, 5, 4)

        # Multiply with a weight with batch dimension
        y6 = self.relu(y5)
        y6 = y6.matmul(w)   # (B, 4, 6, 5, 4) @ (B, 4, 6, 4, 3) -> (B, 4, 6, 5, 3)

        # Swap x and weight
        y7 = self.relu(y6)
        y7 = self.weight_6.matmul(y7)   # (3, 5) @ (B, 4, 6, 5, 3) -> (B, 4, 6, 3, 3)

        return y7

class TestGeneralShape(TestCase):
    def __init__(self, methodName='runTest', seed=1, generate=False,
                 device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName, seed, 'test_general_shape_data', generate, device=device, dtype=dtype)
        self.rtol = 1e-4

    def test(self):
        model = GeneralShapeModel().to(device=self.default_device, dtype=self.default_dtype)
        input = torch.randn(
            (BATCH_SIZE, 3), device=self.default_device, dtype=self.default_dtype)
        eps = 100
        ptb = PerturbationLpNorm(norm=np.inf, eps=eps)
        x = BoundedTensor(input, ptb)
        # w is an unperturbed input, but still have batch dimension
        w = torch.randn((BATCH_SIZE, 4, 6, 4, 3),
                        device=self.default_device, dtype=self.default_dtype)
        lirpa_model = BoundedModule(model, (x, w), device=self.default_device)

        lb, ub = lirpa_model.compute_bounds((x, w), method="backward")

        # # Test by sampling
        # sample_ptb = torch.rand(BATCH_SIZE, *input.shape[1:]) * 2 * eps - eps
        # sample_inputs = input[0] + sample_ptb
        # sample_output = model(sample_inputs, w)
        # assert (sample_output <= ub).all()
        # assert (sample_output >= lb).all()

        self.result = []
        for node in lirpa_model.nodes():
            if type(node) == BoundMatMul:
                self.result.append((node.lower, node.upper))
        self.result.append((lb, ub))

        self.check()

if __name__ == '__main__':
    testcase = TestGeneralShape(generate=False)
    testcase.setUp()
    testcase.test()
