"""Test BoundConstant"""
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.perturbations import *
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE


class cnn_MNIST(nn.Module):
    def __init__(self):
        super(cnn_MNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 4, stride=2, padding=1)
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(-1, 784)
        x = 2.0 * x
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return 0.5 * x

class TestConstant(TestCase):
    
    def __init__(self, methodName='runTest', generate=False,
                 device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName,
            seed=1, ref_name='constant_test_data',
            generate=generate,
            device=device, dtype=dtype)

    def test(self):
        model = cnn_MNIST()
        checkpoint = torch.load("../examples/vision/pretrained/mnist_cnn_small.pth", map_location=self.default_device)
        model.load_state_dict(checkpoint)

        N = 2
        n_classes = 10
        image = torch.randn(N, 1, 28, 28)
        image = image.to(device=self.default_device,
                         dtype=self.default_dtype) / 255.0

        model = BoundedModule(model, torch.empty_like(image), device=self.default_device)
        eps = 0.3
        norm = np.inf
        ptb = PerturbationLpNorm(norm=norm, eps=eps)
        image = BoundedTensor(image, ptb)
        pred = model(image)
        lb, ub = model.compute_bounds()

        assert lb.shape == ub.shape == torch.Size((2, 10))

        self.result = (lb, ub)
        if self.reference:
            self.reference = (
                self.reference[0].to(
                    device=self.default_device, dtype=self.default_dtype),
                self.reference[1].to(
                    device=self.default_device, dtype=self.default_dtype)
            )

        self.rtol = 5e-4
        self.check()

class ScalarZerosLikeModel(nn.Module):
    """zeros_like of a 0-d buffer exports as Shape -> ConstantOfShape([])."""

    def __init__(self):
        super().__init__()
        self.register_buffer('b', torch.tensor(2.0))

    def forward(self, x):
        return ((x * x).sum(-1) - torch.zeros_like(self.b)).unsqueeze(-1)


def test_constant_of_shape_scalar_has_no_batch_dim():
    """A 0-d ConstantOfShape output cannot carry batch_dim 0.

    With batch_dim 0 the subtraction's backward reduced over a dimension that does
    not exist (IndexError); hs065 crashed this way on its Kahan-compensation terms.
    """
    x_L = torch.tensor([[-1.0, 0.5]])
    x_U = torch.tensor([[1.0, 2.0]])
    model = BoundedModule(ScalarZerosLikeModel(), (x_L + x_U) / 2)
    x = BoundedTensor((x_L + x_U) / 2, PerturbationLpNorm(x_L=x_L, x_U=x_U))
    lb, ub = model.compute_bounds(x=(x,), method='CROWN')
    assert torch.isfinite(lb).all() and torch.isfinite(ub).all()
    assert float(lb) <= 0.25 + 1e-6 and float(ub) >= 5.0 - 1e-6
    node = next(n for n in model.nodes() if type(n).__name__ == 'BoundConstantOfShape')
    assert node.batch_dim == -1



if __name__ == '__main__':
    # Change to generate=True when genearting reference results
    testcase = TestConstant(generate=False)
    testcase.setUp()
    testcase.test()
