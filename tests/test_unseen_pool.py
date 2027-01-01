import torch

from brain_act.evidence_pool import EvidencePool


def test_pool_is_shared_across_kits_and_piece_order():
    with torch.random.fork_rng():
        torch.manual_seed(51121)
        x = torch.randn(6, 5, 4, 2)
        m = EvidencePool()
        torch.nn.init.normal_(m.mix[-1].weight)
        idx = [1, 3, 0, 2]
        y = m(x)
        torch.testing.assert_close(y[:, :, idx], m(x[:, :, idx]))
        torch.testing.assert_close(y[:, 2], m(x[:, 2]))
        m(x).square().mean().backward()
        assert all(
            w.grad is not None and w.grad.isfinite().all() for w in m.parameters()
        )


def test_pooled_inventory_uses_both_views_and_preserves_kit_order():
    from brain_act.detail import JointHead
    from brain_act.fragment import FragmentReadout

    with torch.random.fork_rng():
        torch.manual_seed(99180)
        head = JointHead()
        head.fragment = FragmentReadout()
        head.pool = EvidencePool()
        vision = torch.randn(2, 28, 5)
        inputs = [torch.randn(2, 28, 16, 48, requires_grad=True) for _ in range(2)]
        presence, count = head(vision, inputs)
        assert presence.shape == (2, 4, 4) and count.shape == (2, 4, 5)
        idx = [2, 0, 3, 1]
        permuted = [v.unflatten(2, (4, 4))[:, :, idx].flatten(2, 3) for v in inputs]
        q, n = head(vision, permuted)
        torch.testing.assert_close(presence[:, idx], q)
        torch.testing.assert_close(count[:, idx], n)
        presence.sum().backward()
        assert all(v.grad.abs().max().item() > 0 for v in inputs)
