import os
import numpy as np
import pytest
import torch
import torch.nn as nn
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.operators import BoundLeakyRelu, BoundMax
from auto_LiRPA.perturbations import PerturbationLpNorm
from auto_LiRPA.utils import *
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE 


class LeakyMaxModel(nn.Module):
    """Share the scaled input between a maximum and a separate output."""

    def __init__(self, reverse_max=False, reverse_mul=False, native=False,
                 slope=0.25):
        super().__init__()
        self.reverse_max = reverse_max
        self.reverse_mul = reverse_mul
        self.native = native
        self.slope = slope

    def forward(self, x):
        scaled = self.slope * x if self.reverse_mul else x * self.slope
        if self.native:
            maximum = torch.nn.functional.leaky_relu(x, negative_slope=self.slope)
        else:
            maximum = (torch.maximum(scaled, x) if self.reverse_max
                       else torch.maximum(x, scaled))
        return torch.cat((maximum, scaled), dim=-1)


@pytest.mark.parametrize('method', ('IBP', 'forward', 'CROWN', 'alpha-CROWN'))
@pytest.mark.parametrize('same_slope', (False, True))
@pytest.mark.parametrize('reverse_max,reverse_mul,dtype,slope', (
    (False, False, torch.float32, 0.25), (True, False, torch.float64, 0.5),
    (False, True, torch.float64, 0.125), (True, True, torch.float32, 0.75)))
def test_shared_input_max_uses_leaky_relu(method, same_slope, reverse_max,
                                        reverse_mul, dtype, slope):
    """Exact leaky maxima retain native bounds and their other consumers."""
    # Each row includes negative, positive, crossing, and point intervals.
    lower = torch.tensor([[-3., 1., -1., 0.5], [-2., 2., -2., 0.]], dtype=dtype)
    upper = torch.tensor([[-2., 2., 2., 0.5], [-1., 3., 1., 0.]], dtype=dtype)
    source = LeakyMaxModel(reverse_max, reverse_mul, slope=slope)
    options = {'same_slope': same_slope, 'compare_crown_with_ibp': False,
               'optimize_bound_args': {'iteration': 2}}
    models = [BoundedModule(model, (lower + upper) / 2, device='cpu',
                            bound_opts=options)
              for model in (source, LeakyMaxModel(native=True, slope=slope))]
    ancestors = models[0]._ancestors_of(models[0].final_node())
    assert sum(type(node) is BoundLeakyRelu for node in ancestors) == 1
    assert not any(type(node) is BoundMax for node in ancestors)

    for shift in (0., 0.125):
        current_lower, current_upper = lower + shift, upper + shift
        center = (current_lower + current_upper) / 2
        box = BoundedTensor(center, PerturbationLpNorm(
            x_L=current_lower, x_U=current_upper))
        bounds = []
        for model in models:
            torch.testing.assert_close(model(center), source(center))
            bounds.append(model.compute_bounds(x=(box,), method=method))
        # Both outputs are monotone, so their endpoint values give exact ranges.
        expected = (source(current_lower), source(current_upper))
        for actual, native in zip(bounds[0], bounds[1]):
            torch.testing.assert_close(actual, native)
            assert actual.dtype == dtype
        tolerance = 1e-5 if dtype == torch.float32 else 1e-12
        assert torch.all(bounds[0][0] <= expected[0] + tolerance)
        assert torch.all(bounds[0][1] >= expected[1] - tolerance)
        # Stable branches and the independently retained scaled output are affine.
        affine = torch.cat((
            (current_lower >= 0) | (current_upper <= 0),
            torch.ones_like(current_lower, dtype=torch.bool)), dim=-1)
        for actual, endpoint in zip(bounds[0], expected):
            torch.testing.assert_close(actual[affine], endpoint[affine])
        if method == 'IBP':
            for actual, endpoint in zip(bounds[0], expected):
                torch.testing.assert_close(actual, endpoint)

        # Ordinary calls reuse their input; optimized slopes are reused by CROWN.
        reuse_method = 'CROWN' if method == 'alpha-CROWN' else method
        reused = [model.compute_bounds(
            method=reuse_method, reuse_alpha=(method == 'alpha-CROWN'))
            for model in models]
        for actual, native in zip(reused[0], reused[1]):
            torch.testing.assert_close(actual, native)
        assert torch.all(reused[0][0] <= expected[0] + tolerance)
        assert torch.all(reused[0][1] >= expected[1] - tolerance)
        for actual, endpoint in zip(reused[0], expected):
            torch.testing.assert_close(actual[affine], endpoint[affine])


@pytest.mark.parametrize('variant', (
    'independent-input', 'runtime-coefficient', 'parameter', 'buffer', 'vector',
    'promoted-dtype', 'expanded-shape', 'slope-outside-range'))
def test_leaky_max_fusion_requires_a_scalar_shared_input_identity(variant):
    """Other maxima preserve live operands, shapes, and dtype promotion."""
    class OtherMaxModel(nn.Module):
        def __init__(self):
            super().__init__()
            if variant == 'parameter':
                self.coefficient = nn.Parameter(torch.tensor(0.25))
            elif variant == 'buffer':
                self.register_buffer('coefficient', torch.tensor(0.25))

        def forward(self, x, y):
            coefficient = 0.25
            operand = y if variant == 'independent-input' else x
            if variant == 'runtime-coefficient':
                coefficient = y
            elif variant in ('parameter', 'buffer'):
                coefficient = self.coefficient
            elif variant == 'vector':
                coefficient = torch.tensor([0.25, 0.5])
            elif variant == 'promoted-dtype':
                coefficient = torch.tensor([0.25], dtype=torch.float64)
            elif variant == 'expanded-shape':
                coefficient = torch.tensor([[[0.25]]])
            elif variant == 'slope-outside-range':
                coefficient = 2.0
            return torch.maximum(x, operand * coefficient)

    x = torch.tensor([[-2., 1.], [-1., 2.]])
    # Equal values at construction still belong to independent runtime inputs.
    y = x.clone()
    source = OtherMaxModel()
    model = BoundedModule(source, (x, y), device='cpu')
    ancestors = model._ancestors_of(model.final_node())
    assert any(type(node) is BoundMax for node in ancestors)
    for other_input in (y, y + 0.5):
        expected = source(x, other_input)
        actual = model(x, other_input)
        torch.testing.assert_close(actual, expected)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
    if variant == 'parameter':
        # Updating the model coefficient changes the function after construction.
        with torch.no_grad():
            source.coefficient.fill_(0.5)
            next(model.parameters()).fill_(0.5)
        torch.testing.assert_close(model(x, y), source(x, y))


def test_leaky_max_single_element_tensor_preserves_rebound_dtype():
    """A dimensioned coefficient preserves promotion when the input is rebound."""
    class TensorCoefficient(nn.Module):
        def forward(self, x):
            return torch.maximum(x, x * torch.tensor([0.1], dtype=torch.float64))

    expected = torch.tensor([[-0.1]], dtype=torch.float64)
    initial = torch.tensor([[-1.]], dtype=torch.float64)
    model = BoundedModule(TensorCoefficient(), initial, device='cpu')
    torch.testing.assert_close(model(initial), expected, rtol=0, atol=0)

    rebound = initial.float()
    point = BoundedTensor(rebound, PerturbationLpNorm(x_L=rebound, x_U=rebound))
    torch.testing.assert_close(model(point), expected, rtol=0, atol=0)
    for bound in model.compute_bounds(method='IBP'):
        torch.testing.assert_close(bound, expected, rtol=0, atol=0)


class Test_Model(nn.Module):
    def __init__(self):
        super(Test_Model, self).__init__()

        self.seq1 = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1)
        )

        self.seq2 = nn.Sequential(
            nn.Conv2d(1, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1)
        )

        self.seq3 = nn.Sequential(
            nn.Conv2d(32, 8, 2, stride=2, padding=1),
            nn.ReLU(),
            Flatten(),
            nn.Linear(8*4*4,100),
            nn.ReLU(),
            nn.Linear(100, 10)
        )

    def forward(self, x):
        return self.seq3(torch.max(self.seq1(x), self.seq2(x)))

class TestMinMax(TestCase):
    def __init__(self, methodName='runTest', generate=False, device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName,
            seed=1, ref_name='min_max_test_data', generate=generate,
            device=device, dtype=dtype)

    def test(self):
        self.result = []
        for conv_mode in ['patches', 'matrix']:
            for use_shared_alpha in [True, False]:
                model = Test_Model().to(device=self.default_device, dtype=self.default_dtype)
                checkpoint = torch.load(
                    os.path.join(os.path.dirname(__file__), '../examples/vision/pretrained/test_min_max.pth'),
                    map_location=self.default_device)
                model.load_state_dict(checkpoint)

                # Original: downloads full MNIST dataset (not xdist-safe)
                # test_data = torchvision.datasets.MNIST(
                #     './data', train=False, download=True,
                #     transform=torchvision.transforms.ToTensor())
                # image = test_data.data[:N].view(N,1,28,28)
                mnist_data = np.load(os.path.join(os.path.dirname(__file__), 'data', 'test_samples', 'mnist_test_2.npy'))

                N = 2
                image = torch.from_numpy(mnist_data[:N]).view(N,1,28,28)
                image = image.to(device=self.default_device,
                                 dtype=self.default_dtype) / 255.0

                lirpa_model = BoundedModule(model, torch.empty_like(image), device=image.device, bound_opts={"conv_mode": conv_mode})

                eps = 0.3
                ptb = PerturbationLpNorm(eps = eps)
                image = BoundedTensor(image, ptb)

                lirpa_model.set_bound_opts({
                    'optimize_bound_args': {
                        'iteration': 5,
                        'lr_alpha': 0.1,
                        'use_shared_alpha': use_shared_alpha,
                    }
                })
                lb, ub = lirpa_model.compute_bounds(x=(image,), method='CROWN-Optimized')
                print(lb, ub)

                self.result.append((lb, ub))

        self.setUp()
        self.rtol = 1e-4
        self.check()

if __name__ == "__main__":
    testcase = TestMinMax(generate=False)
    testcase.test()
