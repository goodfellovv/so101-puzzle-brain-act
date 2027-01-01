import torch

from brain_act.availability import AnyVisible, Approval, Visibility
from training.unseen_approval import examples
from training.unseen_disappearance import DEV, TRAIN, labels
from training.unseen_grip_data import MODELS
from training.unseen_texture import read


def test_removals():
    for seed, _, n, _ in (TRAIN, DEV):
        counts = set()
        for i in range(48 * n):
            ids, removed, y = labels(seed, i)
            assert (removed is None) == (i % 2 == 0)
            for k, part in enumerate(ids):
                if part < 4:
                    assert y[part] == (k != removed)
            counts.add((removed is not None, int(y.sum())))
        assert len(counts) == 9


def test_permutations():
    net = Visibility().eval()
    x = torch.randn(6, 4, 4, 26)
    p = [3, 0, 1, 2]
    torch.testing.assert_close(net(x)[:, p], net(x[:, p]))
    torch.testing.assert_close(net(x), net(x[:, :, p]))
    torch.testing.assert_close(net(x)[[2, 0, 4]], net(x[[2, 0, 4]]))


def test_pairs():
    a, b, t = examples()
    assert a.shape == (20, 10) and b.shape == (20, 2)
    assert int((a.argmax(-1) != t).sum()) == 1
    assert len(torch.unique(torch.cat([a, b], -1), dim=0)) == 20
    if (MODELS / "u135.pt").exists():
        net = Approval()
        net.load_state_dict(read(MODELS / "u135.pt"))
        assert torch.equal(net(a, b).argmax(-1), t)


def test_whole_set():
    net = AnyVisible().eval()
    x = torch.randn(6, 4, 4, 26)
    p = [3, 0, 1, 2]
    torch.testing.assert_close(net(x), net(x[:, p]))
    torch.testing.assert_close(net(x), net(x[:, :, p]))
    torch.testing.assert_close(net(x), net(x)[:, :1].expand(-1, 4, -1))


def test_visual_review_empty_batch():
    from reference_policy import ConfirmingACT

    empty = torch.zeros(0, 4)
    collection = torch.zeros(0, 3)
    b = torch.empty(0, 3, 4, 2)
    extra = ConfirmingACT.confirmation(None, b, collection, empty)
    assert extra[0].shape == (0, 2)
    net = torch.nn.Module()
    net.approval = Approval()
    option = torch.randn(3, 10)
    ids = torch.empty(0, dtype=torch.long)
    actual = ConfirmingACT.review(net, option, ids, *extra)
    assert torch.equal(actual, option)
