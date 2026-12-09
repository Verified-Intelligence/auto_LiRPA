"""Finite inputs and signed specifications must not manufacture certificates."""
from math import exp

import pytest
import torch

from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
from auto_LiRPA.patches import Patches


class Exp(torch.nn.Module):
    def forward(self, x):
        return x.exp()


@pytest.mark.parametrize('coefficient', [-1., 0., 1.])
def test_exp_overflow_with_either_specification_sign(coefficient):
    lower = torch.tensor([[709.]], dtype=torch.float64)
    upper = torch.tensor([[710.]], dtype=torch.float64)
    net = BoundedModule(Exp(), lower)
    x = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
    lo, hi = net.compute_bounds(x=(x,), method='CROWN',
                               C=torch.full((1, 1, 1), coefficient, dtype=lower.dtype))
    assert not lo.isnan().any() and not hi.isnan().any()
    if coefficient == 0:
        assert lo.item() == hi.item() == 0
    elif coefficient < 0:
        assert lo.item() == -torch.inf and hi.item() <= 0


def test_division_graph_evaluates_its_actual_numerator():
    class Divide(torch.nn.Module):
        def forward(self, x):
            return (x + 1) / (x + 2).sqrt()
    x = torch.tensor([[2.]], dtype=torch.float64)
    from types import SimpleNamespace
    from auto_LiRPA.operators.bivariate import BoundDiv
    from auto_LiRPA.operators.convex_concave import BoundSqrt
    numerator = SimpleNamespace(inputs=[SimpleNamespace(forward_value=x)])
    div = BoundDiv(inputs=[numerator, BoundSqrt(attr={'device': 'cpu'})])
    assert torch.equal(div.forward(x+1, (x+2).sqrt()), Divide()(x))
    assert torch.equal(BoundedModule(Divide(), x)(x), Divide()(x))


def test_exp_overflow_with_mixed_specification_signs():
    lower = torch.full((1, 2), 709., dtype=torch.float64)
    upper = torch.full_like(lower, 710.)
    net = BoundedModule(Exp(), lower)
    x = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
    lo, hi = net.compute_bounds(x=(x,), method='CROWN', C=lower.new_tensor([[[-1., 1.]]]))
    assert lo.item() == -torch.inf and hi.item() == torch.inf


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('coefficient', [-1., 0., 1.])
def test_exp_crown_preserves_finite_and_overflowing_patch_rows(sparse, coefficient):
    lower = torch.tensor([[[[0., 709.]]]], dtype=torch.float64)
    upper = torch.tensor([[[[1., 710.]]]], dtype=torch.float64)
    net = BoundedModule(Exp(), lower, bound_opts={'conv_mode': 'patches'})
    x = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
    if sparse:
        coefficients = lower.new_full((2, 1, 1, 1, 1), coefficient)
        unstable_idx = (torch.tensor([0, 0]), torch.tensor([0, 0]), torch.tensor([0, 1]))
    else:
        coefficients = lower.new_full((1, 1, 1, 2, 1, 1, 1), coefficient)
        unstable_idx = None
    C = Patches(coefficients, shape=coefficients.shape, output_shape=lower.shape,
                unstable_idx=unstable_idx)
    root = net.input_name[0]
    lo, hi, affine = net.compute_bounds(
        x=(x,), method='CROWN', C=C, return_A=True,
        needed_A_dict={net.final_name: {root}})
    if coefficient > 0:
        expected_lo, expected_hi = [0.5 * exp(0.5), 0.], [exp(1), torch.inf]
    elif coefficient < 0:
        expected_lo, expected_hi = [-exp(1), -torch.inf], [-0.5 * exp(0.5), 0.]
    else:
        expected_lo = expected_hi = [0., 0.]
    torch.testing.assert_close(lo.flatten(), lower.new_tensor(expected_lo))
    torch.testing.assert_close(hi.flatten(), lower.new_tensor(expected_hi))
    for name in ('lA', 'uA'):
        patches = affine[net.final_name][root][name]
        assert isinstance(patches, Patches)
        if coefficient:
            assert coefficient * patches.patches.flatten()[0] > 0
        else:
            assert (patches.patches == 0).all()
        assert patches.patches.flatten()[1] == 0

    if sparse:
        lower_only, _ = net.compute_bounds(x=(x,), method='CROWN', C=C, bound_upper=False)
        torch.testing.assert_close(lower_only, lo)


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('values', [(1., -1.), (-1., 1.), (0., 0.), (1., 0.), (-1., 0.)])
def test_exp_mixed_patch_rows_discard_only_the_selected_unavailable_side(sparse, values):
    lower = torch.tensor([[[[0., 709.]]]], dtype=torch.float64)
    upper = lower + 1
    net = BoundedModule(Exp(), lower, bound_opts={'conv_mode': 'patches'})
    coefficients = lower.new_tensor(values).reshape(
        (1, 1, 1, 1, 2) if sparse else (1, 1, 1, 1, 1, 1, 2))
    index = (torch.tensor([0]),) * 3 if sparse else None
    # Dense specifications retain the output grid; append a zero row for the
    # second position, which is padding for this width-two convolution.
    if not sparse:
        coefficients = torch.cat((coefficients, torch.zeros_like(coefficients)), dim=3)
    C = Patches(coefficients, shape=coefficients.shape, output_shape=lower.shape,
                padding=(0, 1, 0, 0), unstable_idx=index)
    x = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
    lo, hi, affine = net.compute_bounds(x=(x,), method='CROWN', C=C, return_A=True,
                                       needed_A_dict={net.final_name: set(net.input_name)})
    assert not lo.isnan().any() and not hi.isnan().any()
    record = affine[net.final_name][net.input_name[0]]
    lo, hi = lo.flatten()[0], hi.flatten()[0]
    if values[1] < 0:
        assert lo.item() == -torch.inf and torch.isfinite(hi).all()
        assert (record['lA'].patches == 0).all() and torch.isneginf(record['lbias'].flatten()[0])
    elif values[1] > 0:
        assert hi.item() == torch.inf and torch.isfinite(lo).all()
        assert (record['uA'].patches == 0).all() and torch.isposinf(record['ubias'].flatten()[0])
    else:
        expected = ((.5*exp(.5), exp(1)) if values[0] > 0 else
                    (-exp(1), -.5*exp(.5)) if values[0] < 0 else (0., 0.))
        torch.testing.assert_close(lo, lower.new_tensor(expected[0]))
        torch.testing.assert_close(hi, lower.new_tensor(expected[1]))


def test_exp_zero_matrix_coefficient_preserves_the_other_finite_coordinate():
    lower = torch.tensor([[0., 709.]], dtype=torch.float64)
    upper = lower + 1
    net = BoundedModule(Exp(), lower)
    x = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
    C = lower.new_tensor([[[1., 0.], [-1., 0.], [0., 0.]]])
    lo, hi = net.compute_bounds(x=(x,), method='CROWN', C=C)
    torch.testing.assert_close(lo, lower.new_tensor([[.5*exp(.5), -exp(1), 0.]]))
    torch.testing.assert_close(hi, lower.new_tensor([[exp(1), -.5*exp(.5), 0.]]))


@pytest.mark.parametrize('batch_dim, optimized', [(0, False), (0, True), (-1, False)])
def test_finite_exp_keeps_native_bounds_and_gradients(batch_dim, optimized):
    from types import SimpleNamespace
    from auto_LiRPA.operators.activation_base import BoundOptimizableActivation
    from auto_LiRPA.operators.convex_concave import BoundExp
    results = []
    for implementation in (BoundOptimizableActivation.bound_backward, BoundExp.bound_backward):
        lower = torch.tensor([[.1, .3]], dtype=torch.float64, requires_grad=True)
        upper = torch.tensor([[.8, 1.]], dtype=torch.float64, requires_grad=True)
        if batch_dim == -1:
            lower = lower.squeeze(0).detach().requires_grad_()
            upper = upper.squeeze(0).detach().requires_grad_()
        incoming = lower.new_tensor([[[1., -2.]], [[0., 3.]]], requires_grad=True)
        x = SimpleNamespace(lower=lower, upper=upper)
        node = BoundExp(attr={'device': 'cpu'}, options={})
        node.batch_dim = batch_dim
        leaves = [incoming, lower, upper]
        if optimized:
            node.opt_stage = 'opt'
            alpha = ((lower + upper)/2).detach().expand(2, 2, 1, 2).clone().requires_grad_()
            node.alpha['end'] = alpha
            leaves.append(alpha)
        As, lb, ub = implementation(node, incoming, incoming, x,
                                    start_node=SimpleNamespace(name='end'), start_shape=2)
        outputs = (*As[0], lb, ub)
        # Compare each side separately: summing lower and upper derivatives
        # would hide a swapped sign convention at zero.
        gradients = tuple(g for v in outputs for g in torch.autograd.grad(
            v.sum(), leaves, retain_graph=True, allow_unused=True))
        results.append((outputs, gradients))
    for actual, reference in zip(results[1], results[0]):
        for a, b in zip(actual, reference):
            if b is None:
                assert a is None
            else:
                torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_exp_crown_discards_an_overflowing_lower_offset():
    lower = torch.tensor([[700.]], dtype=torch.float64)
    upper = torch.tensor([[701.]], dtype=torch.float64)
    net = BoundedModule(Exp(), lower)
    x = BoundedTensor(lower, PerturbationLpNorm(x_L=lower, x_U=upper))
    root = net.input_name[0]
    lo, _, affine = net.compute_bounds(
        x=(x,), method='CROWN', C=lower.new_tensor([[[-1000.]]]),
        bound_upper=False, return_A=True, needed_A_dict={net.final_name: {root}})

    row = affine[net.final_name][root]
    assert torch.isneginf(lo).all()
    assert torch.equal(row['lA'], torch.zeros_like(row['lA']))
    assert torch.isneginf(row['lbias']).all()
