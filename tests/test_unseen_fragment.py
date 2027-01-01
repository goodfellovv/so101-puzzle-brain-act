import math

import torch

from brain_act.fragment import FragmentReadout
from training.unseen_fragment import nll


def test_probabilities():
    # A specific set of k distinct visible items can have 4!/(4-k)! orders.
    for k in range(5):
        row = torch.arange(4)[None] < k
        actual = nll(torch.zeros(1, 4, 5), row)
        expected = math.log(5**4 / math.perm(4, k))
        assert abs(actual - expected) < 1e-5
    x = torch.randn(8, 4, 5, requires_grad=True)
    mask = torch.rand(8, 4) > 0.5
    a = nll(x, mask)
    torch.testing.assert_close(a, nll(x[:, [3, 1, 0, 2]], mask))
    a.backward()
    assert x.grad.isfinite().all() and (x.grad.abs().sum(-1) > 0).all()


def test_evidence_permutations():
    model = FragmentReadout()
    torch.nn.init.normal_(model.refine[-1].weight)
    x = torch.randn(2, 4, 16, 16)
    prior = torch.randn(2, 4, 4)
    y = model(x, prior)
    by_kit = x.unflatten(2, (4, 4))
    p = [3, 1, 0, 2]
    torch.testing.assert_close(y, model(x[:, p], prior))
    torch.testing.assert_close(
        y[:, p], model(by_kit[:, :, p].flatten(2, 3), prior[:, p])
    )
    torch.testing.assert_close(
        y[:, :, p], model(by_kit[:, :, :, p].flatten(2, 3), prior[:, :, p])
    )
