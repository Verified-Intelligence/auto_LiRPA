"""Graph-local operator resolution and propagation policy contracts."""

import pytest
import torch
from torch import nn

from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.backward_bound import add_constant_node
from auto_LiRPA.interval_bound import _interval_propagate
from auto_LiRPA.operators.base import Bound, Interval
from auto_LiRPA.operators.bivariate import BoundMul
from auto_LiRPA.operators.convex_concave import BoundReciprocal
from auto_LiRPA.operators.linear import BoundLinear
from auto_LiRPA.patches import Patches
from auto_LiRPA.perturbations import PerturbationLpNorm


def _box(x, radius=.2):
    return BoundedTensor(x, PerturbationLpNorm(x_L=x - radius, x_U=x + radius))


def _assert_same(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert torch.equal(actual.contiguous().view(torch.uint8),
                           expected.contiguous().view(torch.uint8))
    elif isinstance(expected, Patches):
        assert isinstance(actual, Patches)
        _assert_same(vars(actual), vars(expected))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_same(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            _assert_same(a, b)
    else:
        assert actual == expected


class _PassThrough:
    """Apply the native arithmetic through each extension boundary."""

    def begin_backward(self, model, degree_out, batch_size):
        self.model = model
        return self

    constant_node = staticmethod(add_constant_node)

    def bound_backward(self, node, lA, uA, **kwargs):
        return node.bound_backward(lA, uA, *node.inputs, **kwargs)

    def add_bias(self, lb, ub, lower_b, upper_b):
        return lb + lower_b, ub + upper_b

    def before_concretize(self, lb, ub, batch_size, output_dim):
        return lb, ub

    def finish(self, node, C, lb, ub):
        return lb, ub

    def input_intervals(self, node):
        return [Interval(inp.lower, inp.upper) for inp in node.inputs]

    def interval_propagate(self, model, node, intervals, input_states, **kwargs):
        return _interval_propagate(node, intervals, input_states, **kwargs)

    def keep_gap(self, node, bounds):
        pass

    bound_box = staticmethod(BoundLinear._bound_box)

    def widen_box(self, root, A, bound, sign):
        return bound

    def widen_constant_root(self, A, fv, out, sign, root, *, input_shape):
        return out

    def widen_bias(self, lb, ub, roots):
        return lb, ub

    def add(self, b1, b2, sign):
        return b1 + b2

    def sanitize(self, lb, ub):
        return lb, ub


@pytest.mark.parametrize('method', ['IBP', 'CROWN', 'alpha-CROWN'])
def test_pass_through_preserves_bounds_and_affine_records(method):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        net = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2))
    x = torch.tensor([[.4, .6], [.3, .5]], dtype=net[0].weight.dtype)
    opts = {'conv_mode': 'matrix', 'sparse_intermediate_bounds': False,
            'optimize_bound_args': {'iteration': 3}}

    def compute(policy):
        model = BoundedModule(net, x, device='cpu', bound_opts=opts)
        model.relaxation_policy = policy
        C = x.new_tensor([[[1., -1.]]] * x.shape[0])
        return model.compute_bounds(
            x=(_box(x),), method=method, C=C, return_A=method != 'IBP')

    _assert_same(compute(_PassThrough()), compute(None))


def test_policy_receives_patches_and_preserves_affine_records():
    class PatchPolicy(_PassThrough):
        def before_concretize(self, lb, ub, batch_size, output_dim):
            self.carriers = [A for root in self.model.roots()
                             if root.name in self.model.input_name
                             for A in (root.lA, root.uA) if A is not None]
            return lb, ub

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(321)
        net = nn.Sequential(nn.Conv2d(1, 2, 2), nn.ReLU(), nn.Conv2d(2, 1, 1))
    x = net[0].weight.new_zeros(1, 1, 3, 3)
    model = BoundedModule(net, x, device='cpu', bound_opts={'conv_mode': 'patches'})
    needed = {model.final_name: set(model.input_name)}

    def compute():
        C = Patches(identity=1, shape=(1, 1, 2, 2, 1, 1, 1),
                    output_shape=(1, 1, 2, 2))
        return model.compute_bounds(x=(_box(x, .5),), method='CROWN',
                                    C=C, return_A=True, needed_A_dict=needed)

    expected = compute()
    policy = PatchPolicy()
    model.relaxation_policy = policy
    actual = compute()
    # A Patches carrier at concretization exercises the patch-specific path.
    assert policy.carriers and all(isinstance(A, Patches) for A in policy.carriers)
    _assert_same(actual, expected)


def test_policy_can_invalidate_a_saved_affine_row():
    class DiscardFirstRow(_PassThrough):
        def finish(self, node, C, lb, ub):
            records = self.model.A_dict[node.name]
            for entry in records.values():
                for side, infinity in [('l', -torch.inf), ('u', torch.inf)]:
                    A, bias = entry[side + 'A'].clone(), entry[side + 'bias'].clone()
                    A[:, 0] = 0
                    bias[:, 0] = infinity
                    entry[side + 'A'], entry[side + 'bias'] = A, bias

            return lb, ub

    x = torch.tensor([[.1, 2.]])
    model = BoundedModule(nn.ReLU(), x, device='cpu')
    target = model.final_name
    end = model.input_name[0]

    def affine_record(net):
        _, _, A = net.compute_bounds(
            x=(_box(x),), method='CROWN', return_A=True, C=torch.eye(2).unsqueeze(0),
            needed_A_dict={target: {end}})
        return A[target][end]

    expected = affine_record(model)
    other = BoundedModule(nn.ReLU(), x, device='cpu')
    model.relaxation_policy = DiscardFirstRow()
    entry = affine_record(model)
    for side, infinity in [('l', -torch.inf), ('u', torch.inf)]:
        assert (entry[side + 'A'][:, 0] == 0).all()
        assert (entry[side + 'bias'][:, 0] == infinity).all()
        for suffix in ('A', 'bias'):
            key = side + suffix
            _assert_same(entry[key][:, 1:], expected[key][:, 1:])
    _assert_same(affine_record(other), expected)


@pytest.mark.parametrize('complex_denominator', [False, True])
def test_division_rewrite_preserves_operator_mapping(complex_denominator):
    class Divide(nn.Module):
        def forward(self, x):
            denominator = torch.softmax(x, dim=-1) if complex_denominator else x + 1
            return x.exp() / denominator

    class MappedGraph(BoundedModule):
        replacements = {cls: type('Mapped' + cls.__name__, (cls,), {})
                        for cls in (BoundMul, BoundReciprocal)}

        def bound_class(self, cls):
            return self.replacements.get(cls, cls)

    x = torch.tensor([[.3, .4]])
    opts = {'softmax': 'complex', 'fixed_reducemax_index': True}
    plain = BoundedModule(Divide(), x, device='cpu', bound_opts=opts)
    mapped = MappedGraph(Divide(), x, device='cpu', bound_opts=opts)
    _assert_same(plain(x), mapped(x))
    mul = mapped.final_node()
    reciprocal = mul.inputs[1]
    assert type(mul) is mapped.replacements[BoundMul]
    assert type(reciprocal) is mapped.replacements[BoundReciprocal]
    assert not reciprocal.from_complex_node
    if complex_denominator:
        # The outer division and the internal Softmax division have separate owners.
        inner = reciprocal.inputs[0]
        assert type(inner) is BoundMul
        assert type(inner.inputs[1]) is BoundReciprocal
        assert inner.from_complex_node == 'BoundSoftmax'
    _assert_same(mapped.compute_bounds(x=(_box(x, .1),), method='CROWN'),
                 plain.compute_bounds(x=(_box(x, .1),), method='CROWN'))


def test_aten_override_leaves_other_fallbacks_native():
    class IndexAddFallback(torch.autograd.Function):
        @staticmethod
        def forward(ctx, data, index, source):
            return torch.index_add(data, 1, index, source)

        @staticmethod
        def symbolic(g, data, index, source):
            dim = g.op('Constant', value_t=torch.tensor(1))
            return g.op('aten::ATen', data, dim, index, source,
                        operator_s='index_add', overload_name_s='').setType(data.type())

    class IndexAddOverride(Bound):
        def forward(self, data, dim, index, source):
            return torch.index_add(data, int(dim), index, source) + 10

    class TwoFallbacks(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('index', torch.tensor([0, 2]))
            self.register_buffer('source', torch.tensor([[2., 3.]]))
            self.register_buffer('at_zero', torch.tensor(.25))

        def forward(self, x):
            indexed = IndexAddFallback.apply(x, self.index, self.source)
            return torch.cat((indexed, torch.heaviside(x, self.at_zero)), dim=1)

    x = torch.tensor([[-1., 0., 2.]])
    model = BoundedModule(TwoFallbacks(), x, device='cpu',
                          custom_ops={'aten::index_add': IndexAddOverride})
    torch.testing.assert_close(model(x), x.new_tensor([[11., 10., 15., 0., .25, 1.]]))


def test_linear_box_dispatch_is_explicitly_opt_in():
    class CustomLinear(BoundLinear):
        @staticmethod
        def _bound_box(*args):
            result = BoundLinear._bound_box(*args)
            return Interval(result.lower - 1, result.upper + 1)

    box = Interval(torch.tensor([[1.]]), torch.tensor([[2.]]))
    weight = torch.tensor([[3.]])
    op = CustomLinear(attr={'transB': 1}, options={})
    for enabled, expected in [(False, (3., 6.)), (True, (2., 7.))]:
        op.use_bound_box = enabled
        bounds = op.interval_propagate(box, Interval(weight, weight), w=weight)
        assert (bounds.lower.item(), bounds.upper.item()) == expected
