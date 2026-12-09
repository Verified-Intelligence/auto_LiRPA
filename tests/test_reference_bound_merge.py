"""Reference intersection preserves finite values and computed gradients."""
import torch
from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm


def test_reference_bounds_tighten_unbounded_intermediate_values():
    model = torch.nn.Sequential(
        torch.nn.Linear(1, 1), torch.nn.Tanh(), torch.nn.Linear(1, 1)).double()
    with torch.no_grad():
        for layer in (model[0], model[2]):
            layer.weight.fill_(1)
            layer.bias.zero_()
    center = torch.zeros(1, 1, dtype=torch.float64)
    bounded = BoundedModule(model, center)
    first = next(n for n in bounded.nodes() if type(n).__name__ == 'BoundLinear')
    x = BoundedTensor(center, PerturbationLpNorm(
        x_L=torch.full_like(center, -3.), x_U=torch.ones_like(center)))
    lower, upper = bounded.compute_bounds(
        x=(x,), method='CROWN', bound_upper=False, reference_bounds={
            first.name: (torch.full_like(center, -3), torch.full_like(center, 3))})
    assert not torch.isnan(lower).any() and upper is None
    assert torch.equal(first.lower, torch.full_like(center, -3.))
    assert torch.equal(first.upper, torch.ones_like(center))


def test_reference_merge_preserves_values_and_finite_gradients():
    from auto_LiRPA.bound_general import _tighten_with_reference

    # A reference can replace an infinite endpoint, a large finite endpoint
    # whose difference would round away the reference, or select signed zero.
    lo = torch.tensor([-torch.inf, -2**24, 1., -1.], dtype=torch.float32, requires_grad=True)
    hi = torch.tensor([torch.inf, 2**24, 3., 1.], dtype=torch.float32, requires_grad=True)
    ref_lo = torch.tensor([-1., 1.5, 0., -0.], dtype=torch.float32, requires_grad=True)
    ref_hi = torch.tensor([4., 2.5, 9., -0.], dtype=torch.float32, requires_grad=True)
    new_lo, new_hi = _tighten_with_reference(ref_lo, ref_hi, lo, hi)
    assert torch.equal(new_lo.detach(), lo.new_tensor([-1., 1.5, 1., -0.]))
    assert torch.equal(new_hi.detach(), hi.new_tensor([4., 2.5, 3., -0.]))
    assert torch.signbit(new_lo[-1]) and torch.signbit(new_hi[-1])
    (new_lo.sum() + new_hi.sum()).backward()
    assert torch.equal(lo.grad, lo.new_tensor([0., 1., 1., 1.]))
    assert torch.equal(hi.grad, hi.new_tensor([0., 1., 1., 1.]))
    assert ref_lo.grad is None and ref_hi.grad is None
