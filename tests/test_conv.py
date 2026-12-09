import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import auto_LiRPA.operators.activation_base as activation_base
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.operators.bivariate import BoundMul
from auto_LiRPA.operators.convolution import (
    BoundConv, BoundConvTranspose, should_convert_patches_before_transpose)
from auto_LiRPA.operators.relu import BoundRelu
from auto_LiRPA.patches import Patches, insert_zeros
from auto_LiRPA.perturbations import *
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE

class cnn_model(nn.Module):
    def __init__(self, layers, padding, stride, linear):
        super(cnn_model, self).__init__()
        self.module_list = []
        channel = 1
        length = 28
        for i in range(layers):
            self.module_list.append(nn.Conv2d(channel, 3, 4, stride = stride, padding = padding))
            channel = 3
            length = (length + 2 * padding - 4)//stride + 1
            assert length > 0
            self.module_list.append(nn.ReLU())
        self.module_list.append(nn.Flatten())
        if linear:
            self.module_list.append(nn.Linear(3 * length * length, 256))
            self.module_list.append(nn.Linear(256, 10))
        self.model = nn.Sequential(*self.module_list)

    def forward(self, x):
        x = self.model(x)
        return x


class ConstantRootConvModel(nn.Module):
    """A convolutional model with an input normalization constant root."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            'input_mean',
            torch.tensor(
                [[[[0.1, -0.2, 0.3, -0.4]]]],
                dtype=DEFAULT_DTYPE, device=DEFAULT_DEVICE))
        self.conv1 = nn.Conv2d(
            1, 4, (1, 4), dtype=DEFAULT_DTYPE, device=DEFAULT_DEVICE)
        self.conv2 = nn.Conv2d(
            4, 1, 1, dtype=DEFAULT_DTYPE, device=DEFAULT_DEVICE)

    def forward(self, x):
        x = x - self.input_mean
        x = torch.relu(self.conv1(x))
        return self.conv2(x).flatten(1)


class _ConvSigmoidReLU(nn.Module):
    """The downstream ReLU sparsifies specs propagated through Sigmoid."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.sigmoid = nn.Sigmoid()
        self.conv2 = nn.Conv2d(4, 4, 3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(4 * 8 * 8, 3)

    def forward(self, x):
        x = self.sigmoid(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.fc(x.flatten(1))


class _ParallelConvTranspose(nn.Module):
    """Two upsampling branches share the same input and output grids."""

    def __init__(self):
        super().__init__()
        self.wide = nn.ConvTranspose2d(1, 1, 4, stride=2, padding=1, bias=False)
        self.narrow = nn.ConvTranspose2d(1, 1, 2, stride=2, bias=False)
        self.output = nn.Conv2d(1, 1, 3, padding=1, bias=False)

    def forward(self, x):
        return self.output(self.wide(x) + self.narrow(x))


class _ShiftedProduct(nn.Module):
    """Both multiplication operands vary with the perturbed input."""

    def forward(self, x):
        return x * (x + 0.5)


class TestConv(TestCase):
    def __init__(self, methodName='runTest', generate=False,
                 device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName,
            seed=1, ref_name=None,
            generate=generate,
            device=device, dtype=dtype)

    def test(self):
        models = [1, 2, 3]
        paddings = [1, 2]
        strides = [1, 3]

        N = 2
        n_classes = 10
        image = torch.randn(N, 1, 28, 28, dtype=self.default_dtype, device=self.default_device)
        image = image / 255.0

        for layer_num in models:
            for padding in paddings:
                for stride in strides:
                    for linear in [True, False]:
                        model_ori = cnn_model(layer_num, padding, stride, linear)
                        print('Model:', model_ori)
                        model_ori = model_ori.to(
                            device=self.default_device, dtype=self.default_dtype)

                        model = BoundedModule(model_ori, image, device=self.default_device, bound_opts={"conv_mode": "patches"})
                        eps = 0.3
                        ptb = PerturbationLpNorm(x_L=image-eps, x_U=image+eps)
                        image = BoundedTensor(image, ptb)
                        pred = model(image)
                        lb, ub = model.compute_bounds()

                        model = BoundedModule(model_ori, image, device=self.default_device, bound_opts={"conv_mode": "matrix"})
                        pred = model(image)
                        lb_ref, ub_ref = model.compute_bounds()

                        if linear:
                            assert lb.shape == ub.shape == torch.Size((N, n_classes))
                        self.assertEqual(lb, lb_ref)
                        self.assertEqual(ub, ub_ref)

                        if not linear and layer_num == 1:
                            pred = model(image)
                            lb_forward, ub_forward = model.compute_bounds(method='forward')
                            self.assertEqual(lb, lb_forward)
                            self.assertEqual(ub, ub_forward)
                            pred = model(image)
                            lb_forward, ub_forward = model.compute_bounds(method='dynamic-forward+backward')
                            self.assertEqual(lb, lb_forward)
                            self.assertEqual(ub, ub_forward)


def _check_convtranspose_identity_bounds(model, x_L, x_U):
    """Compare identity patches and matrix bounds with exact corner extrema."""
    x0 = (x_L + x_U) / 2
    x = BoundedTensor(x0, PerturbationLpNorm(x_L=x_L, x_U=x_U))
    # A scalar input or nonnegative weights make these corners exact extrema.
    left, right = model(x_L), model(x_U)
    expected = (torch.minimum(left, right), torch.maximum(left, right))
    batch, channels, height, width = left.shape
    for conv_mode in ('matrix', 'patches'):
        bounded_model = BoundedModule(
            model, x0, device='cpu', bound_opts={'conv_mode': conv_mode})
        C = None
        if conv_mode == 'patches':
            # Symbolic identity patches select every output directly.
            C = Patches(
                identity=1, output_shape=left.shape,
                shape=(channels, batch, height, width, channels, 1, 1))
        bounds = bounded_model.compute_bounds(x=(x,), C=C, method='CROWN')
        for bound, exact in zip(bounds, expected):
            torch.testing.assert_close(bound, exact, rtol=1e-5, atol=1e-6)


def test_convtranspose_identity_spatial_weights():
    """An asymmetric signed kernel preserves each output's spatial coefficients."""
    x_L = torch.tensor([[[[0.9]]]], dtype=torch.float32, device='cpu')
    x_U = torch.tensor([[[[1.1]]]], dtype=torch.float32, device='cpu')
    model = nn.Sequential(
        nn.Conv2d(1, 1, 1), nn.ReLU(), nn.ConvTranspose2d(1, 1, 3),
    ).to(device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        model[0].weight.fill_(2)
        model[0].bias.fill_(0.5)
        model[2].weight.copy_(torch.tensor([
            [[[1., -2., 3.], [-4., 5., -6.], [7., -8., 9.]]],
        ]))
        model[2].bias.fill_(3)
    _check_convtranspose_identity_bounds(model, x_L, x_U)


@pytest.mark.parametrize('in_channels,out_channels,bias,stride,padding', [
    pytest.param(2, 2, True, 1, 0, id='channel-order'),
    pytest.param(2, 1, True, 1, 0, id='unequal-channels'),
    pytest.param(1, 1, False, 1, 0, id='without-bias'),
    pytest.param(1, 1, True, 2, 1, id='upsampling'),
])
def test_convtranspose_identity_channels_and_geometry(
        in_channels, out_channels, bias, stride, padding):
    """Identity patches preserve channels, bias, batch values, and spatial support."""
    x0 = torch.arange(
        1., 2 * in_channels * 4 + 1, dtype=torch.float32, device='cpu',
    ).reshape(2, in_channels, 2, 2)
    model = nn.Sequential(nn.ReLU(), nn.ConvTranspose2d(
        in_channels, out_channels, 3, stride=stride, padding=padding,
        bias=bias)).to(device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        weight = model[1].weight
        weight.copy_(torch.arange(
            1., weight.numel() + 1, dtype=weight.dtype, device=weight.device,
        ).reshape_as(weight))
        if bias:
            model[1].bias.copy_(torch.arange(
                3., 3. + out_channels, dtype=weight.dtype, device=weight.device))
    _check_convtranspose_identity_bounds(model, x0 - 0.1, x0 + 0.1)


def test_patches_constant_root_matches_matrix_mode():
    """CROWN handles a broadcast constant root before a patches-mode conv."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = ConstantRootConvModel()
    x_L = torch.full(
        (2, 1, 1, 4), -5.0, dtype=DEFAULT_DTYPE, device=DEFAULT_DEVICE)
    x_U = torch.full(
        (2, 1, 1, 4), 5.0, dtype=DEFAULT_DTYPE, device=DEFAULT_DEVICE)
    x = BoundedTensor(
        torch.zeros_like(x_L), PerturbationLpNorm(x_L=x_L, x_U=x_U))

    bounds = {}
    for conv_mode in ('patches', 'matrix'):
        bounded_model = BoundedModule(
            model, torch.zeros_like(x_L),
            bound_opts={
                'conv_mode': conv_mode,
                'sparse_intermediate_bounds': False,
            },
            device=DEFAULT_DEVICE)
        bounds[conv_mode] = bounded_model.compute_bounds(
            x=(x,), method='CROWN')

    patches_lb, patches_ub = bounds['patches']
    matrix_lb, matrix_ub = bounds['matrix']
    assert patches_lb.shape == patches_ub.shape == (2, 1)
    torch.testing.assert_close(patches_lb, matrix_lb, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(patches_ub, matrix_ub, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('op_type,stride', [
    pytest.param(BoundConv, (2, 1), id='conv'),
    pytest.param(BoundConvTranspose, (2, 2), id='convtranspose'),
])
@pytest.mark.parametrize('spacing', [1, 3])
def test_conv_patch_merge_matches_explicit_zero_kernel(op_type, stride, spacing):
    """Native dilation preserves merged coefficients and their input/weight gradients."""
    # Coefficients: (spec, batch, out_h, out_w, output_channel, patch_h, patch_w).
    coeff_shape = (2, 2, 1, 1, 3, 2, 3)
    coeffs = torch.linspace(
        -1., 1., math.prod(coeff_shape), dtype=torch.float32, device='cpu',
    ).reshape(coeff_shape).requires_grad_()
    weight_shape = (3, 2, 2, 2) if op_type is BoundConv else (2, 3, 2, 2)
    weight = torch.linspace(
        -0.75, 0.5, math.prod(weight_shape), dtype=coeffs.dtype, device=coeffs.device,
    ).reshape(weight_shape).requires_grad_()
    inputs = [SimpleNamespace(perturbed=True),
              SimpleNamespace(lower=weight, perturbed=False)]
    op = op_type(
        attr={'kernel_shape': [2, 2], 'pads': [0, 0, 0, 0],
              'strides': stride, 'dilations': [1, 1], 'group': 1},
        inputs=inputs, options={'conv_mode': 'patches'})
    # The input extent keeps the merged coefficients in patches form.
    op.input_shape = (2, 2, 16, 16)
    op.output_shape = (2, 3, 8, 15) if op_type is BoundConv else (2, 3, 32, 32)
    # Masked coefficients isolate kernel composition from boundary handling.
    incoming = Patches(coeffs, stride=1, padding=0, shape=coeff_shape,
                       inserted_zeros=spacing - 1, padding_pos_masked=True)
    A, _, _ = op.bound_backward(incoming, None, *inputs)
    actual = A[0][0].patches

    # Explicit zero insertion defines the same kernel spacing.
    kernel = weight if op_type is BoundConv else weight.transpose(0, 1).flip(-1, -2)
    # ConvTranspose's layer stride is encoded in patch metadata.
    merge_stride = stride if op_type is BoundConv else 1
    expected = F.conv_transpose2d(
        coeffs.flatten(0, 3), insert_zeros(kernel, spacing - 1), stride=merge_stride)
    expected = expected.reshape(*coeff_shape[:-3], *expected.shape[-3:])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    probe = torch.linspace(
        -1., 1., expected.numel(), dtype=expected.dtype, device=expected.device,
    ).reshape_as(expected)
    grad_native = torch.autograd.grad(actual, (coeffs, weight), probe)
    grad_explicit = torch.autograd.grad(expected, (coeffs, weight), probe)
    for native, explicit in zip(grad_native, grad_explicit):
        torch.testing.assert_close(native, explicit, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('width,convert', [(3, False), (4, False), (5, True)])
def test_convtranspose_premerge_threshold(width, convert):
    """Early conversion uses fewer coefficients than the merged patch."""
    weight = torch.ones(1, 1, 2, 2, dtype=torch.float32, device='cpu')
    incoming = Patches(torch.ones(
        1, 1, 1, 1, 1, 3, width, dtype=torch.float32, device='cpu'))
    # Incoming/outgoing matrices cost 16 + 4; merged patches cost 16, 20, or 24.
    assert should_convert_patches_before_transpose(
        incoming, (1, 1, 2, 2), (1, 1, 4, 4), weight) is convert


def test_convtranspose_premerge_allocation_dtype():
    """The coefficient-count estimate applies to buffers with matching dtypes."""
    weight = torch.ones(1, 1, 2, 2, dtype=torch.float32, device='cpu')
    incoming = Patches(torch.ones(1, 1, 1, 1, 1, 3, 5, dtype=torch.float32, device='cpu'))
    shapes = ((1, 1, 2, 2), (1, 1, 4, 4))
    assert not should_convert_patches_before_transpose(
        incoming, *shapes, weight.double())
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert not should_convert_patches_before_transpose(
            incoming, *shapes, weight)


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('kernel,spacing,premerge', [
    pytest.param(5, 2, True, id='before-merge'),
    pytest.param(3, 1, False, id='after-merge'),
])
def test_convtranspose_patch_fallback_matches_matrix(
        kernel, spacing, premerge, sparse, monkeypatch):
    """Both conversion routes preserve coefficients, biases, and compact storage."""
    weight = torch.linspace(-1., 1., 32, dtype=torch.float32, device='cpu').reshape(2, 1, 4, 4)
    inputs = [SimpleNamespace(perturbed=True),
              SimpleNamespace(lower=weight, perturbed=False),
              SimpleNamespace(lower=weight.new_tensor([-0.5]), perturbed=False)]
    op = BoundConvTranspose(
        attr={'kernel_shape': [4, 4], 'pads': [0, 0, 0, 0],
              'strides': [2, 2], 'dilations': [1, 1], 'group': 1},
        inputs=inputs, options={'conv_mode': 'patches'})
    op.input_shape, op.output_shape = (2, 2, 3, 3), (2, 1, 8, 8)
    windows = 7 * spacing + 1
    shape = (2, 2, windows, windows, 1, kernel, kernel)
    indices = None
    if sparse:
        indices = tuple(torch.tensor(values, device='cpu') for values in (
            (1, 0, 1), (windows - 1, 0, 3), (windows - 1, 1, 4)))
        shape = (3, 2, 1, kernel, kernel)
    coefficients = torch.linspace(
        -0.5, 1., math.prod(shape), dtype=weight.dtype, device='cpu').reshape(shape)
    incoming = [Patches(
        scale * coefficients, padding=kernel // 2, shape=shape,
        inserted_zeros=spacing - 1, unstable_idx=indices,
        output_shape=(2, 2, windows, windows)) for scale in (1., -0.5)]
    dense = [A.to_matrix(op.output_shape).transpose(0, 1) for A in incoming]
    expected, expected_lb, expected_ub = op.bound_backward(*dense, *inputs)

    # The first route avoids the merge; the second converts its materialized result.
    merges = []
    original_merge = F.conv_transpose2d

    def record_merge(*args, **kwargs):
        merges.append(True)
        return original_merge(*args, **kwargs)

    monkeypatch.setattr(F, 'conv_transpose2d', record_merge)
    actual, lbias, ubias = op.bound_backward(*incoming, *inputs)
    assert bool(merges) == (not premerge)
    for got, want in zip(actual[0], expected[0]):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
        assert got.untyped_storage().nbytes() == got.numel() * got.element_size()
    torch.testing.assert_close(lbias, expected_lb, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ubias, expected_ub, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('width,convert', [(1, False), (2, False), (3, True)])
def test_convtranspose_postmerge_threshold(width, convert):
    """Materialized patches stay in patch form at equal matrix storage size."""
    weight = torch.ones(1, 1, 2, 2, dtype=torch.float32, device='cpu')
    inputs = [SimpleNamespace(perturbed=True), SimpleNamespace(lower=weight, perturbed=False)]
    op = BoundConvTranspose(
        attr={'kernel_shape': [2, 2], 'pads': [0, 0, 0, 0],
              'strides': [2, 2], 'dilations': [1, 1], 'group': 1},
        inputs=inputs, options={'conv_mode': 'patches'})
    op.input_shape, op.output_shape = (1, 1, 2, 3), (1, 1, 4, 6)
    index = torch.tensor([0], device='cpu')
    incoming = Patches(
        torch.ones(1, 1, 1, 1, width, dtype=weight.dtype, device='cpu'),
        unstable_idx=(index,) * 3, output_shape=(1, 1, 4, 7 - width))
    # The merged kernel costs 4, 6, or 8 entries; the input-grid matrix costs 6.
    coefficients, _, _ = op.bound_backward(incoming, None, *inputs)
    assert isinstance(coefficients[0][0], torch.Tensor) is convert


@pytest.mark.parametrize('sparse', [False, True])
def test_convtranspose_matrix_fallback_through_relu(sparse, monkeypatch):
    """Converted coefficients propagate through ReLU with matrix-equivalent bounds."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(395)
        model = nn.Sequential(
            nn.ConvTranspose2d(1, 2, 4, stride=2, device='cpu', dtype=torch.float32), nn.ReLU(),
            nn.ConvTranspose2d(2, 1, 4, stride=2, device='cpu', dtype=torch.float32), nn.ReLU(),
            nn.ConvTranspose2d(1, 1, 4, stride=2, device='cpu', dtype=torch.float32),
            nn.Conv2d(1, 2, 1, device='cpu', dtype=torch.float32), nn.ReLU(), nn.AvgPool2d(30),
        ).eval()
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                layer.bias.zero_()
        # Mixed kernel signs produce unstable ReLUs; one positive channel stays stable.
        model[4].weight.copy_(torch.tensor([
            [-0.1, -0.1, 0.1, 0.1], [-0.1, -0.1, 0.1, 0.1],
            [0.1, 0.1, -0.1, -0.1], [0.1, 0.1, -0.1, -0.1],
        ], device='cpu').reshape_as(model[4].weight))
        model[5].weight[0].zero_()
        model[5].bias[0] = 1.
        model[5].weight[1].fill_(1.)
        model[5].bias[1] = 0.0001
        model[2].bias.fill_(0.0001)
    x0 = torch.zeros(2, 1, 2, 2, dtype=torch.float32, device='cpu')
    x0[1, 0] = x0.new_tensor([[0.02, -0.01], [0.015, -0.025]])
    x = BoundedTensor(x0, PerturbationLpNorm(eps=1.))
    converted = []
    original_backward = BoundRelu.bound_backward

    def record_relu(node, lower, upper, *args, **kwargs):
        # This ReLU precedes the transpose layer whose input grid is (2, 6, 6).
        if tuple(node.inputs[0].output_shape[1:]) == (2, 6, 6):
            converted.extend(A for A in (lower, upper) if isinstance(A, torch.Tensor))
        return original_backward(node, lower, upper, *args, **kwargs)

    bounds = {}
    for mode in ('matrix', 'patches'):
        bounded = BoundedModule(model, x0, device='cpu', bound_opts={
            'conv_mode': mode, 'sparse_intermediate_bounds': sparse,
            'sparse_conv_intermediate_bounds': sparse,
            'sparse_intermediate_bounds_with_ibp': sparse})
        if mode == 'patches':
            monkeypatch.setattr(BoundRelu, 'bound_backward', record_relu)
        result = bounded.compute_bounds(x=(x,), method='CROWN')
        intermediate = tuple(value for node in bounded.nodes() if isinstance(node, BoundRelu)
                             for value in (node.inputs[0].lower, node.inputs[0].upper))
        bounds[mode] = (*result, *intermediate)
    assert converted
    for actual, expected in zip(bounds['patches'], bounds['matrix']):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('activation,shared', [
    pytest.param(nn.Sigmoid, False, id='full-spec-alpha'),
    pytest.param(nn.Hardtanh, True, id='shared-spec-alpha'),
    pytest.param(_ShiftedProduct, False, id='bilinear-alpha'),
    pytest.param(_ShiftedProduct, True, id='shared-bilinear-alpha'),
])
@pytest.mark.parametrize('kernel', [3, 5], ids=['after-merge', 'before-merge'])
def test_convtranspose_sparse_matrix_alpha(activation, shared, kernel, monkeypatch):
    """Sparse matrix rows select alpha consistently during optimization and reuse."""
    model = nn.Sequential(
        activation(), nn.ConvTranspose2d(1, 1, 4, stride=2),
        nn.Conv2d(1, 2, kernel, padding=kernel // 2), nn.ReLU(),
        nn.Flatten(), nn.Linear(128, 1, bias=False),
    ).to(device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        model[1].weight.fill_(1.)
        model[1].bias.zero_()
        model[2].weight.zero_()
        model[2].bias.copy_(model[2].bias.new_tensor([1., -1.]))
        model[2].weight[1, 0, kernel // 2, kernel // 2] = 1.
        model[5].weight.fill_(1. / 128)
    # One output channel is positive and constant; the other has unstable ReLUs.
    x0 = torch.linspace(-0.2, 0.2, 18, dtype=torch.float32, device='cpu').reshape(2, 1, 3, 3)
    x = BoundedTensor(x0, PerturbationLpNorm(eps=1.))
    stages = set()
    # Mul owns its bilinear backward path; unary activations use the base path.
    operator = (BoundMul if activation is _ShiftedProduct
                else activation_base.BoundOptimizableActivation)
    original_backward = operator.bound_backward

    def record_alpha(node, lower, upper, *args, **kwargs):
        if (node.opt_stage in ('opt', 'reuse')
                and isinstance(kwargs.get('unstable_idx'), tuple)
                and isinstance(lower if lower is not None else upper, torch.Tensor)):
            stages.add(node.opt_stage)
        return original_backward(node, lower, upper, *args, **kwargs)

    bounds = {}
    for mode in ('matrix', 'patches'):
        bounded = BoundedModule(model, x0, device='cpu', bound_opts={
            'conv_mode': mode, 'sparse_intermediate_bounds': True,
            'sparse_conv_intermediate_bounds': True,
            'optimize_bound_args': {
                'iteration': 2, 'fix_interm_bounds': False, 'use_shared_alpha': shared,
            }})
        if mode == 'patches':
            monkeypatch.setattr(operator, 'bound_backward', record_alpha)
        optimized = bounded.compute_bounds(x=(x,), method='CROWN-Optimized')
        reused = bounded.compute_bounds(x=(x,), method='CROWN', reuse_alpha=True)
        bounds[mode] = (*optimized, *reused)
    assert stages == {'opt', 'reuse'}
    for actual, expected in zip(bounds['patches'], bounds['matrix'], strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_convtranspose_parallel_matrix_and_patches(monkeypatch):
    """Branches with different coefficient layouts accumulate exact affine bounds."""
    model = _ParallelConvTranspose().to(device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                layer.weight.fill_(1.)
    x0 = torch.arange(1., 26., dtype=torch.float32, device='cpu').reshape(1, 1, 5, 5)
    x_L, x_U = x0 - 0.125, x0 + 0.125
    x = BoundedTensor(x0, PerturbationLpNorm(x_L=x_L, x_U=x_U))
    # A 6x6 patch converts to a 5x5 matrix; the other branch keeps its 4x4 patch.
    mixed_spacings = []
    original_add = Patches.__add__

    def record_add(patches, other):
        if isinstance(other, torch.Tensor):
            mixed_spacings.append(patches.inserted_zeros + 1)
        return original_add(patches, other)

    monkeypatch.setattr(Patches, '__add__', record_add)
    output_shape = model(x0).shape
    C = Patches(
        identity=1, shape=(1, 1, 1, 1, 1), output_shape=output_shape,
        unstable_idx=tuple(torch.tensor([i], device='cpu') for i in (0, 4, 4)))
    bounded = BoundedModule(model, x0, device='cpu', bound_opts={'conv_mode': 'patches'})
    bounds = bounded.compute_bounds(x=(x,), C=C, method='CROWN')
    # Positive weights make the two input corners the exact output extrema.
    for actual, corner in zip(bounds, (x_L, x_U), strict=True):
        torch.testing.assert_close(actual, model(corner)[:, :, 4, 4], rtol=1e-5, atol=1e-5)
    assert 2 in mixed_spacings


def test_sparse_patches_activation_matches_dense_spec(monkeypatch):
    """Sparse Patches select the same activation coefficients as dense specs."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = _ConvSigmoidReLU().to(torch.float64)
        x = torch.randn(1, 1, 8, 8, dtype=torch.float64)
    bounded_input = BoundedTensor(x, PerturbationLpNorm(eps=0.05))

    sparse_unfolds = []
    original_unfold = activation_base.maybe_unfold_patches

    # Record the actual sparse-spec selection through the optimized activation.
    # A tuple unstable_idx identifies Patches specs; output_shape gives their
    # full count before selection.
    def record_sparse_unfold(d_tensor, last_A, alpha_lookup_idx=None):
        if (d_tensor is not None and isinstance(last_A, Patches)
                and isinstance(last_A.unstable_idx, tuple)):
            sparse_unfolds.append((
                last_A.unstable_idx[0].numel(),
                math.prod(last_A.output_shape[1:4])))
        return original_unfold(d_tensor, last_A, alpha_lookup_idx)

    monkeypatch.setattr(
        activation_base, 'maybe_unfold_patches', record_sparse_unfold)

    bounds = {}
    for sparse in (True, False):
        bounded_model = BoundedModule(
            model, x, device='cpu',
            bound_opts={
                'conv_mode': 'patches',
                'sparse_intermediate_bounds': sparse,
            })
        bounds[sparse] = bounded_model.compute_bounds(
            x=(bounded_input,), method='CROWN-Optimized')
        if sparse:
            # Require a proper subset so the dense comparison exercises the
            # sparse unfolding path rather than two equivalent dense runs.
            assert any(0 < selected < full for selected, full in sparse_unfolds)

    for sparse_bound, dense_bound in zip(bounds[True], bounds[False]):
        torch.testing.assert_close(
            sparse_bound, dense_bound, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    'transpose_specs,conv_kernel,input_size,position,eps,expected', [
        # Each transpose entry is (kernel size, padding), with stride 2.
        # This interior output has weights 1, 2, 2, 4 on inputs 10, 11, 18, 19.
        pytest.param(((2, 0), (2, 0)), 3, 8, (8, 8), 0.1,
                     (143.1, 144.9), id='interior'),
        # The bottom-right output equals the last input value, 25.
        pytest.param(((4, 1), (2, 0)), 1, 5, (19, 19), 0.125,
                     (24.875, 25.125), id='boundary'),
        # The retained output sums all four inputs, with total radius 4 * eps.
        pytest.param(((3, 2),), 1, 2, (0, 0), 0.125,
                     (9.5, 10.5), id='zero-inserted-grid'),
    ])
def test_convtranspose_patch_geometry(
        transpose_specs, conv_kernel, input_size, position, eps, expected):
    """Patch coordinates preserve exact bounds for interior and boundary outputs."""
    x0 = torch.arange(
        1., input_size ** 2 + 1, dtype=torch.float32, device='cpu',
    ).reshape(1, 1, input_size, input_size)
    x = BoundedTensor(x0, PerturbationLpNorm(x_L=x0 - eps, x_U=x0 + eps))
    layers = [nn.ConvTranspose2d(1, 1, kernel, stride=2, padding=padding,
                                 bias=False)
              for kernel, padding in transpose_specs]
    layers.append(nn.Conv2d(1, 1, conv_kernel, padding=conv_kernel // 2, bias=False))
    model = nn.Sequential(*layers).to(device='cpu', dtype=torch.float32).eval()
    with torch.no_grad():
        for layer in model:
            layer.weight.fill_(1)
    output_shape = model(x0).shape
    row, column = position

    for conv_mode in ('matrix', 'patches'):
        bounded_model = BoundedModule(
            model, x0, device='cpu', bound_opts={'conv_mode': conv_mode})
        # Both representations select channel 0 at the same output coordinate.
        if conv_mode == 'patches':
            indices = tuple(torch.tensor([i], device='cpu') for i in (0, row, column))
            C = Patches(identity=1, shape=(1, 1, 1, 1, 1),
                        unstable_idx=indices, output_shape=output_shape)
        else:
            C = x0.new_zeros(1, 1, *output_shape[1:])
            C[0, 0, 0, row, column] = 1
        bounds = bounded_model.compute_bounds(x=(x,), C=C, method='CROWN')
        # Full-output matrix bounds retain spatial axes; compare in spec layout.
        for bound, exact in zip(bounds, expected):
            torch.testing.assert_close(
                bound.flatten(1), x0.new_tensor([[exact]]), rtol=1e-5, atol=1e-6)


if __name__ == '__main__':
    testcase = TestConv()
    testcase.test()
