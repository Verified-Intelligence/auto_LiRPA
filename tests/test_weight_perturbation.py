import copy
import subprocess
import numpy as np
import pytest
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE 
import sys
sys.path.append('../examples/vision')
import models
from auto_LiRPA import BoundedModule, BoundedParameter, BoundedTensor
from auto_LiRPA.perturbations import *


@pytest.mark.parametrize('method', ['IBP', 'CROWN'])
@pytest.mark.parametrize('norm', [np.inf, 2])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_parameter_only_branch_preserves_perturbation(method, norm, dtype):
    """A parameter-derived activation retains the parameter's interval."""
    class BiasBranch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = BoundedParameter(
                torch.tensor([0.25], dtype=dtype, device='cpu'),
                PerturbationLpNorm(norm=norm, eps=0.5))

        def forward(self, x):
            return x + torch.relu(-self.bias)

    x = torch.tensor([[2.0], [4.0]], dtype=dtype, device='cpu')
    model = BoundedModule(
        BiasBranch(), x, device='cpu',
        bound_opts={'forward_before_compute_bounds': True})
    bias = next(root for root in model.roots()
                if getattr(root, 'perturbation', None) is not None)
    # The scalar L2 and Linf domains coincide. ReLU(-bias) spans [0, .25]
    # at radius .5 and is exactly zero at radius .125.
    for radius, upper_offset in ((.5, .25), (.125, 0.)):
        bias.perturbation.eps = radius
        for inputs in ((x,), None):
            lower, upper = model.compute_bounds(x=inputs, method=method)
            torch.testing.assert_close(lower, x)
            torch.testing.assert_close(upper, x + upper_offset)
        x = x + 1


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('method', ['IBP', 'CROWN'])
@pytest.mark.parametrize('input_radius,ibp_lower,crown_lower,upper_expected', [
    (0., .5, .5, 1.5), (.25, .125, .375, 1.875),
])
def test_l2_weight_bounds_enclose_data_weight_products(
        dtype, method, input_radius, ibp_lower, crown_lower, upper_expected):
    """Scalar L2 weight bounds enclose products over the data and weight intervals."""
    layer = torch.nn.Linear(1, 1, dtype=dtype, device='cpu')
    with torch.no_grad():
        layer.weight.fill_(1.)
        layer.bias.zero_()
    layer.weight = BoundedParameter(
        layer.weight.detach(), PerturbationLpNorm(norm=2, eps=.5))
    center = torch.ones(2, 1, dtype=dtype, device='cpu')
    model = BoundedModule(layer, center, device='cpu')
    x = BoundedTensor(center, PerturbationLpNorm(norm=np.inf, eps=input_radius))
    # For x in [.75,1.25] and w in [.5,1.5], CROWN reaches the exact product
    # endpoints [.375,1.875]. IBP adds .5*max|x|=.625 around the nominal map,
    # giving the conservative [.125,1.875]. Point data gives [.5,1.5] in both.
    lower_expected = ibp_lower if method == 'IBP' else crown_lower
    for inputs in ((x,), None):
        lower, upper = model.compute_bounds(x=inputs, method=method)
        torch.testing.assert_close(lower, torch.full_like(center, lower_expected))
        torch.testing.assert_close(upper, torch.full_like(center, upper_expected))


def test_parameter_perturbation_with_fixed_labels():
    """Fixed labels select uncertain outputs from a shared parameter."""
    class IndexedBias(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = BoundedParameter(
                torch.tensor([0.5, -0.5, 1.0]),
                PerturbationLpNorm(norm=np.inf, eps=0.25))

        def forward(self, x, labels):
            return torch.gather(x + self.bias, 1, labels.unsqueeze(-1))

    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    labels = torch.tensor([0, 2])
    model = BoundedModule(IndexedBias(), (x, labels), device='cpu')
    # Plain runtime inputs retain graph-analysis perturbation flags. Only the
    # shared bias has a perturbation domain; labels select fixed coordinates.
    for inputs in ((x, labels), None):
        lower, upper = model.compute_bounds(x=inputs, method='CROWN')
        torch.testing.assert_close(lower, torch.tensor([[1.25], [6.75]]))
        torch.testing.assert_close(upper, torch.tensor([[1.75], [7.25]]))


class TestWeightPerturbation(TestCase):
    def __init__(self, methodName='runTest', generate=False, device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(
            methodName, seed=1234,
            ref_name='weight_perturbation_test_data', generate=generate,
            device=device, dtype=dtype)
        self.result = {}

    def test_training(self):
        # python weight_perturbation_training.py --device cpu --scheduler_opts start=1,length=100 --num_epochs 1  --truncate_data 5
        ret = subprocess.run(
            ['python', 'weight_perturbation_training.py',
            '--device', 'cpu',
            '--scheduler_opts', 'start=1,length=100',
            '--num_epochs',  '1',
            '--truncate_data', '5'],
            cwd='../examples/vision', capture_output=True)
        self.assertEqual(ret.returncode, 0, ret.stderr)
        res_test = ret.stdout.decode().split('\n')[-2].split(' ')
        assert abs(float(res_test[-3].split('=')[1]) - 2.246) < 0.01

    def verify_bounds(self, model, x, IBP, method, forward_ret, lb_name, ub_name):
        lb, ub = model(method_opt="compute_bounds", x=(x,), IBP=IBP, method=method)
        self.result[lb_name] = lb.detach().data.clone()
        self.result[ub_name] = ub.detach().data.clone()

        # test gradient backward propagation
        loss = (ub - lb).abs().sum()
        loss.backward()
        # gradient w.r.t input only
        grad = x.grad
        self.result[lb_name+'_grad'] = grad.detach().data.clone()

        if not self.generate:
            assert torch.allclose(self.reference[lb_name], self.result[lb_name], 1e-4, 1e-6)
            assert torch.allclose(self.reference[ub_name], self.result[ub_name], 1e-4, 1e-6)
            assert ((self.reference[lb_name] - self.result[lb_name]).pow(2).sum() < 1e-8)
            assert ((self.reference[ub_name] - self.result[ub_name]).pow(2).sum() < 1e-8)
            assert torch.allclose(self.reference[lb_name+'_grad'],
                                  self.result[lb_name + '_grad'], 1e-4, 1e-6)
            assert ((self.reference[lb_name + '_grad']
                     - self.result[lb_name + '_grad']).pow(2).sum() < 1e-8)

    def test_perturbation(self):
        np.random.seed(123) # FIXME This seed is inconsistent with other seeds (1234)

        model_ori = models.Models['mlp_3layer_weight_perturb'](pert_weight=True, pert_bias=True).eval()
        # The recorded model and input define the bound/gradient problem.
        # Detaching the input gives each run its own gradient leaf.
        if self.reference is None:
            self.result['model'] = model_ori.state_dict()
            self.result['data'] = torch.randn(8, 1, 28, 28)
        else:
            self.result['model'] = self.reference['model']
            self.result['data'] = self.reference['data'].detach().clone()
        model_ori.load_state_dict(self.result['model'])
        state_dict = copy.deepcopy(model_ori.state_dict())
        dummy_input = self.result['data'].requires_grad_()
        inputs = (dummy_input,)

        model = BoundedModule(model_ori, inputs, bound_opts={
            'sparse_intermediate_bounds': False, 'sparse_conv_intermediate_bounds': False, 'sparse_intermediate_bounds_with_ibp': False}, device=self.default_device)
        forward_ret = model(dummy_input)
        model_ori.eval()

        assert torch.isclose(model_ori(dummy_input), model_ori(dummy_input), 1e-8).all()

        def verify_model(pert_weight=True, pert_bias=True, norm=np.inf, lb_name='', ub_name=''):
            model_ori_ = models.Models['mlp_3layer_weight_perturb'](pert_weight=pert_weight, pert_bias=pert_bias, norm=norm).eval()
            model_ori_.load_state_dict(state_dict)
            model_ = BoundedModule(model_ori_, inputs, bound_opts={
                'sparse_intermediate_bounds': False, 'sparse_conv_intermediate_bounds': False, 'sparse_intermediate_bounds_with_ibp': False})
            model_.ptb = model_ori.ptb

            self.verify_bounds(model_, dummy_input, IBP=True, method='backward', forward_ret=forward_ret,
                        lb_name=lb_name + '_CROWN-IBP', ub_name=ub_name + '_CROWN-IBP')  # CROWN-IBP
            self.verify_bounds(model_, dummy_input, IBP=False, method='backward', forward_ret=forward_ret,
                        lb_name=lb_name + '_CROWN', ub_name=ub_name + '_CROWN')  # CROWN

        # Linf
        verify_model(pert_weight=True, pert_bias=True, norm=np.inf, lb_name='l_inf_weights_bias_lb', ub_name='l_inf_weights_bias_ub')
        verify_model(pert_weight=True, pert_bias=False, norm=np.inf, lb_name='l_inf_weights_lb', ub_name='l_inf_weights_ub')
        verify_model(pert_weight=False, pert_bias=True, norm=np.inf, lb_name='l_inf_bias_lb', ub_name='l_inf_bias_ub')

        # L2
        verify_model(pert_weight=True, pert_bias=True, norm=2, lb_name='l_2_weights_bias_lb', ub_name='l_2_weights_bias_ub')
        verify_model(pert_weight=True, pert_bias=False, norm=2, lb_name='l_2_weights_lb', ub_name='l_2_weights_ub')
        verify_model(pert_weight=False, pert_bias=True, norm=2, lb_name='l_2_bias_lb', ub_name='l_2_bias_ub')

        if self.generate:
            self.save()

if __name__ == '__main__':
    testcase = TestWeightPerturbation(generate=False)
    testcase.setUp()
    testcase.reference = testcase._to(testcase.reference, testcase.default_device)
    testcase.reference = testcase._to(testcase.reference, testcase.default_dtype)
    testcase.test_perturbation()
    testcase.test_training()
