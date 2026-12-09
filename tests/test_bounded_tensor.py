"""Tests for explicit BoundedTensor conversion."""

import pytest
import torch

from auto_LiRPA import BoundedTensor
from auto_LiRPA.perturbations import (
    PerturbationL0Norm, PerturbationLinear, PerturbationLpNorm)


def _linear_input(dtype=torch.float32):
    matrix = torch.tensor([[[2.0], [-1.0]]], dtype=dtype)
    bias = torch.tensor([[1.0, 0.5]], dtype=dtype)
    perturbation = PerturbationLinear(
        matrix, matrix, bias, bias,
        torch.tensor([[-1.0]], dtype=dtype),
        torch.tensor([[2.0]], dtype=dtype))
    return BoundedTensor((perturbation.x_L + perturbation.x_U) / 2, perturbation)


def test_to_meta_converts_owned_perturbation_bounds():
    center = torch.tensor([[0.3, 0.4]], dtype=torch.float32)
    bounded_input = BoundedTensor(
        center,
        PerturbationLpNorm(
            norm=float('inf'), x_L=center - 0.1, x_U=center + 0.1),
    )

    converted = bounded_input.to(device='meta')

    assert isinstance(converted, BoundedTensor)
    assert converted.device.type == 'meta'
    assert converted.ptb.x_L.device.type == 'meta'
    assert converted.ptb.x_U.device.type == 'meta'


def test_constrained_domain_requires_construction_on_target():
    lower = torch.tensor([[-1.]])
    upper = -lower
    # The half-space cuts the box in half; dropping it would change the domain.
    ptb = PerturbationLpNorm(x_L=lower, x_U=upper,
                             constraints=(torch.ones(1, 1, 1), torch.zeros(1, 1)))
    bounded = BoundedTensor(torch.zeros_like(lower), ptb)
    assert bounded.cpu().ptb is ptb
    with pytest.raises(NotImplementedError, match='PerturbationLpNorm'):
        bounded.to('meta')


def test_custom_box_subclass_owns_its_conversion():
    class TranslatedBox(PerturbationLpNorm):
        def __init__(self, shift):
            super().__init__(eps=0.5)
            self.shift = shift

    bounded = BoundedTensor(torch.zeros(1), TranslatedBox(torch.ones(1)))
    with pytest.raises(NotImplementedError, match='TranslatedBox'):
        bounded.double()


def test_l0_budget_survives_low_precision_cast():
    # 2049 is a valid integer count but rounds to 2048 in float16.
    ptb = PerturbationL0Norm(eps=torch.tensor(2049))
    bounded = BoundedTensor(torch.zeros(1, 4096), ptb).half()
    assert bounded.dtype == torch.float16
    torch.testing.assert_close(bounded.ptb.eps, ptb.eps)


def test_converted_box_rebuilds_sparse_coordinates():
    lower = torch.tensor([[0., 1., 2., 3.]])
    upper = torch.tensor([[0., 2., 2., 3.]])
    center = (lower + upper) / 2
    bounded = BoundedTensor(center, PerturbationLpNorm(x_L=lower, x_U=upper))
    bounded.ptb.init(center, forward=True)

    converted = bounded.double()
    # Only the second coordinate varies; the three fixed coordinates are bias.
    linear, _, _ = converted.ptb.init(center.double(), forward=True)
    torch.testing.assert_close(linear.lw, torch.tensor([[[0., 1., 0., 0.]]]).double())
    torch.testing.assert_close(linear.lb, torch.tensor([[0., 0., 2., 3.]]).double())


@pytest.mark.parametrize('convert', [
    pytest.param(lambda x: x.double(), id='double'),
    pytest.param(lambda x: x.type(torch.float64), id='type'),
    pytest.param(lambda x: x.type_as(torch.empty((), dtype=torch.float64)),
                 id='type-as'),
])
def test_to_preserves_source_and_nonleaf_gradients(convert):
    source = torch.tensor(
        [[0.3, 0.4]], dtype=torch.float32, requires_grad=True)
    perturbation = PerturbationLpNorm(
        norm=float('inf'), x_L=source - 0.1, x_U=source + 0.1)
    bounded_input = BoundedTensor(source, perturbation)

    converted = convert(bounded_input)

    assert converted.ptb is not perturbation
    assert converted.ptb.x_L.dtype == torch.float64
    assert perturbation.x_L.dtype == torch.float32
    # Nominal values differentiate to the bounded leaf; endpoint expressions
    # retain their independent connection to the tensor defining the domain.
    (converted.sum() + converted.ptb.x_L.sum()).backward()
    torch.testing.assert_close(bounded_input.grad, torch.ones_like(source))
    torch.testing.assert_close(source.grad, torch.ones_like(source))


@pytest.mark.parametrize(
    ('method', 'dtype'),
    (
        ('double', torch.float64),
        ('half', torch.float16),
        ('bfloat16', torch.bfloat16),
        ('float', torch.float32),
    ),
)
def test_dtype_helpers_convert_tensor_and_perturbation(method, dtype):
    center = torch.tensor([[0.3, 0.4]], dtype=torch.float32)
    perturbation = PerturbationLpNorm(
        norm=float('inf'), eps=torch.tensor(0.1, dtype=torch.float32))
    bounded_input = BoundedTensor(center, perturbation)

    converted = getattr(bounded_input, method)()

    assert isinstance(converted, BoundedTensor)
    assert converted.dtype == dtype
    assert converted.ptb is not perturbation
    assert converted.ptb.eps.dtype == dtype
    assert perturbation.eps.dtype == torch.float32


@pytest.mark.parametrize(
    ('convert', 'dtype', 'device'),
    (
        pytest.param(lambda x: x.to(torch.float64), torch.float64, 'cpu',
                     id='positional-dtype'),
        pytest.param(lambda x: x.to('cpu', torch.float64, non_blocking=True),
                     torch.float64, 'cpu', id='device-and-dtype'),
        pytest.param(lambda x: x.to(torch.empty((), dtype=torch.float64)),
                     torch.float64, 'cpu', id='reference-tensor'),
        pytest.param(lambda x: x.to(device='meta'), torch.float32, 'meta',
                     id='device'),
        pytest.param(lambda x: x.double(), torch.float64, 'cpu', id='double'),
        pytest.param(lambda x: x.float(), torch.float32, 'cpu', id='float'),
        pytest.param(lambda x: x.half(), torch.float16, 'cpu', id='half'),
        pytest.param(lambda x: x.bfloat16(), torch.bfloat16, 'cpu', id='bfloat16'),
        pytest.param(lambda x: x.type(torch.float64), torch.float64, 'cpu',
                     id='type-dtype'),
        pytest.param(lambda x: x.type(dtype=torch.float64, non_blocking=True),
                     torch.float64, 'cpu', id='type-keyword'),
        pytest.param(lambda x: x.type('torch.DoubleTensor', True),
                     torch.float64, 'cpu', id='type-string'),
        pytest.param(lambda x: x.type(torch.DoubleTensor), torch.float64, 'cpu',
                     id='type-class'),
        pytest.param(lambda x: x.type_as(torch.empty((), dtype=torch.float64)),
                     torch.float64, 'cpu', id='type-as'),
        pytest.param(lambda x: x.type_as(torch.empty((), device='meta', dtype=torch.float64)),
                     torch.float64, 'meta', id='type-as-device'),
    ),
)
def test_to_converts_linear_input_specification(convert, dtype, device):
    source_dtype = (torch.float64 if dtype == torch.float32 and device == 'cpu'
                    else torch.float32)
    bounded_input = _linear_input(dtype=source_dtype)
    perturbation = bounded_input.ptb

    converted = convert(bounded_input)

    assert isinstance(converted, BoundedTensor)
    assert converted.dtype == dtype
    assert converted.device.type == device
    assert converted.ptb is not perturbation
    assert converted.ptb.lower_A is converted.ptb.upper_A
    for attr in ('x_L', 'x_U', 'lower_A', 'upper_A', 'lower_b', 'upper_b',
                 'input_lb', 'input_ub'):
        source = getattr(perturbation, attr)
        target = getattr(converted.ptb, attr)
        assert source.dtype == source_dtype
        assert source.device.type == 'cpu'
        assert target.dtype == dtype
        assert target.device.type == device
        if device == 'cpu':
            torch.testing.assert_close(target, source.to(dtype=dtype))


@pytest.mark.parametrize('copy', (False, True))
def test_to_linear_storage_follows_copy_argument(copy):
    bounded_input = _linear_input()

    converted = bounded_input.to(copy=copy)

    assert converted.ptb is not bounded_input.ptb
    assert converted.ptb.lower_A is converted.ptb.upper_A
    assert (converted.data_ptr() != bounded_input.data_ptr()) == copy
    assert (converted.ptb.lower_A.data_ptr()
            != bounded_input.ptb.lower_A.data_ptr()) == copy


def test_to_preserves_interval_only_linear_specification():
    lower = torch.tensor([[-2.0, 1.0]], dtype=torch.float32)
    upper = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
    perturbation = PerturbationLinear(
        None, None, None, None, None, None, x_L=lower, x_U=upper)

    converted = BoundedTensor((lower + upper) / 2, perturbation).double()

    torch.testing.assert_close(converted.ptb.x_L, lower.double())
    torch.testing.assert_close(converted.ptb.x_U, upper.double())
    for attr in ('lower_A', 'upper_A', 'lower_b', 'upper_b', 'input_lb', 'input_ub'):
        assert getattr(converted.ptb, attr) is None


@pytest.mark.parametrize('kind', ['box', 'count', 'point'])
def test_type_queries_and_noop_casts_preserve_input_state(kind):
    """Type queries and same-dtype casts preserve nominal storage and domains."""
    center = torch.tensor([[.25, .75]], dtype=torch.float32)
    if kind == 'box':
        perturbation = PerturbationLpNorm(x_L=center - .5, x_U=center + .5)
    elif kind == 'count':
        # The L0 radius counts changed coordinates and retains its integer dtype.
        perturbation = PerturbationL0Norm(eps=torch.tensor(1, dtype=torch.int64))
    else:
        perturbation = None
    bounded_input = BoundedTensor(center, perturbation)

    assert bounded_input.type() == center.type()
    assert bounded_input.ptb is perturbation
    # A reference contributes its dtype/device; the source owns the domain.
    reference = BoundedTensor(center, PerturbationLpNorm(eps=10.))
    for converted in (bounded_input.type(torch.float32),
                      bounded_input.type_as(center),
                      bounded_input.type_as(reference)):
        assert isinstance(converted, BoundedTensor)
        assert converted.data_ptr() == bounded_input.data_ptr()
        torch.testing.assert_close(converted, center)
        if perturbation is None:
            assert converted.ptb is None
        else:
            assert converted.ptb is not perturbation
            if kind == 'box':
                for attr in ('x_L', 'x_U'):
                    original = getattr(perturbation, attr)
                    actual = getattr(converted.ptb, attr)
                    assert actual.data_ptr() == original.data_ptr()
                    torch.testing.assert_close(actual, original)
            else:
                assert converted.ptb.eps.dtype == torch.int64
                torch.testing.assert_close(converted.ptb.eps, perturbation.eps)
