"""Patch matrices preserve real-input coordinates, gradients, and compact storage."""
import math

import pytest
import torch
import torch.nn.functional as F

from auto_LiRPA.patches import Patches, patches_to_matrix, unify_shape


def _basis_matrix(patch, input_shape):
    """Build matrix columns by applying patch windows to individual basis inputs."""
    batch, channels, height, width = input_shape
    pieces = patch.patches
    count = channels * height * width
    basis = torch.eye(count, device=pieces.device, dtype=pieces.dtype).reshape(
        count, 1, channels, height, width).expand(-1, batch, -1, -1, -1)
    spacing = patch.inserted_zeros + 1
    lifted = pieces.new_zeros(count, batch, channels,
                              (height - 1) * spacing + 1, (width - 1) * spacing + 1)
    lifted[..., ::spacing, ::spacing] = basis
    padded = F.pad(lifted, unify_shape(patch.padding))
    sh, sw = (patch.stride, patch.stride) if isinstance(patch.stride, int) else patch.stride
    kh, kw = pieces.shape[-2:]
    windows = padded.unfold(3, kh, sh).unfold(4, kw, sw)
    left, right, top, bottom = unify_shape(patch.output_padding)
    windows = windows[:, :, :, top:windows.shape[3] - bottom,
                      left:windows.shape[4] - right].permute(0, 1, 3, 4, 2, 5, 6)
    if patch.unstable_idx is None:
        values = torch.einsum('nbijchw,obijchw->nboij', windows, pieces)
        return values.permute(1, 2, 3, 4, 0).reshape(batch, -1, channels, height, width)
    _, y, x = patch.unstable_idx
    selected = windows[:, :, y, x].permute(0, 2, 1, 3, 4, 5)
    return torch.einsum('nsbchw,sbchw->bsn', selected, pieces).reshape(
        batch, -1, channels, height, width)


def test_patch_matrix_real_input_coordinates():
    """Spacing and padding select real pixels from each sliding window."""
    pieces = torch.tensor([2., 3., 5.], dtype=torch.float32, device='cpu').reshape(
        1, 1, 1, 1, 1, 1, 3).expand(1, 1, 1, 5, 1, 1, 3)
    patch = Patches(pieces, padding=(1, 1, 0, 0), inserted_zeros=1)
    # The lifted input is [0, x0, 0, x1, 0, x2, 0].
    expected = pieces.new_tensor([
        [3., 0., 0.], [2., 5., 0.], [0., 3., 0.],
        [0., 2., 5.], [0., 0., 3.],
    ]).reshape(1, 5, 1, 1, 3)
    torch.testing.assert_close(
        patch.to_matrix((1, 1, 3)), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        patches_to_matrix(pieces, (1, 3), stride=1, padding=patch.padding,
                          inserted_zeros=1), expected, rtol=0, atol=0)


@pytest.mark.parametrize('spacing,stride,padding,crop,kernel', [
    pytest.param(1, (2, 1), (1, 2, 1, 0), (0, 0, 0, 0), (2, 3), id='padded'),
    pytest.param(3, (2, 3), (1, 2, 2, 1), (1, 0, 1, 1), (3, 2), id='spaced-cropped'),
])
@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('layout', ['contiguous', 'expanded', 'transposed'])
def test_patch_matrix_real_grid_matches_basis(
        spacing, stride, padding, crop, kernel, sparse, layout):
    """Dense/sparse matrices preserve values and source gradients across layouts."""
    batch, channels, height, width, out_channels = 2, 2, 3, 4, 2
    kh, kw = kernel
    oh = (((height - 1) * spacing + 1 + padding[2] + padding[3] - kh)
          // stride[0] + 1 - crop[2] - crop[3])
    ow = (((width - 1) * spacing + 1 + padding[0] + padding[1] - kw)
          // stride[1] + 1 - crop[0] - crop[1])
    indices = None
    shape = (out_channels, batch, oh, ow, channels, kh, kw)
    base_shape = (1, batch, 1, 1, channels, kh, kw) if layout == 'expanded' else shape
    if sparse:
        # Int32 coordinates retain shuffled specifications and a repeated row.
        indices = tuple(torch.tensor(values, dtype=torch.int32, device='cpu') for values in (
            (1, 0, 1, 1), (oh - 1, 0, oh - 1, 1), (ow - 1, 1, ow - 1, 0)))
        shape = (4, batch, channels, kh, kw)
        base_shape = (1, batch, channels, kh, kw) if layout == 'expanded' else shape
    if layout == 'transposed':
        base_shape = (*base_shape[:-2], kw, kh)
    # Small integer coefficients and probes give exact comparisons in FP32.
    source = (torch.arange(math.prod(base_shape), dtype=torch.float32, device='cpu')
              .remainder(11).sub(5).reshape(base_shape).requires_grad_())
    pieces = source.transpose(-1, -2) if layout == 'transposed' else source.expand(shape)
    patch = Patches(
        pieces, stride=stride, padding=padding, inserted_zeros=spacing - 1,
        unstable_idx=indices, output_padding=crop)
    actual = patch.to_matrix((channels, height, width))
    expected = _basis_matrix(patch, (batch, channels, height, width))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.transpose(0, 1).is_contiguous()
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()

    # A dense branch also contributes at real pixels outside the patch support.
    other = torch.ones_like(expected.transpose(0, 1))
    torch.testing.assert_close(
        patch + other, expected.transpose(0, 1) + other, rtol=0, atol=0)

    probe = torch.arange(actual.numel(), dtype=source.dtype, device='cpu').remainder(
        7).sub(3).reshape_as(actual)
    actual_grad, = torch.autograd.grad(actual, source, probe, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, source, probe)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize('input_component', [False, True])
def test_patch_matrix_jacobian_channel_axes(input_component):
    """Jacobian component axes join output and input channels in matrix order."""
    expected = torch.arange(1., 17., dtype=torch.float32, device='cpu').reshape(2, 4, 2, 1, 1)
    # Two output components each contain two specs; both batches have two inputs.
    pieces = expected.reshape(2, 2, 2, 1, 1, 2, 1, 1).transpose(0, 1)
    if input_component:
        pieces = pieces.unsqueeze(6)
    patch = Patches(pieces)
    torch.testing.assert_close(patch.to_matrix((2, 1, 1)), expected, rtol=0, atol=0)
    other = torch.ones_like(expected.transpose(0, 1))
    torch.testing.assert_close(
        patch + other, expected.transpose(0, 1) + other, rtol=0, atol=0)


@pytest.mark.parametrize('fractional', ['indices', 'stride'])
def test_patch_matrix_requires_integer_geometry(fractional):
    """Patch-grid positions and strides use integer coordinates."""
    pieces = torch.ones(1, 1, 1, 2, 3, dtype=torch.float32, device='cpu')
    indices = tuple(torch.tensor([0], device='cpu') for _ in range(3))
    stride = (1, 1)
    if fractional == 'indices':
        indices = tuple(index.float() + 0.5 for index in indices)
    else:
        stride = (1.5, 1)
    patch = Patches(pieces, stride=stride, unstable_idx=indices)
    with pytest.raises(ValueError):
        patch.to_matrix((1, 3, 4))
