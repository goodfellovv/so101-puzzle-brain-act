import torch
from torch import nn

from brain_act.modulation import ModulatedFocus, Modulation
from brain_act.pointing import Multiple


def test_modulation_only_changes_learned_position_features():
    with torch.random.fork_rng():
        torch.manual_seed(1244)
        experts = Multiple([Modulation() for _ in range(3)])
        for branch in experts:
            nn.init.normal_(branch.mix[-1].weight)
        old = nn.Module()
        old.read = old.decode = old.branches = nn.Identity()
        model = ModulatedFocus(old, experts.state_dict()).eval()
        z = torch.randn(24, 576)
        q, decoded, base = torch.randn(3, 24, 4)
        reference = model.experts(z, q, decoded, base)
        result = model.refine(z, q, decoded, base)
        assert not torch.equal(result[:, :2], base[:, :2])
        assert torch.equal(result[:, :2], reference[:, :2])
        assert torch.equal(result[:, 2:], base[:, 2:])
