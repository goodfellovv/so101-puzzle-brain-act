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
