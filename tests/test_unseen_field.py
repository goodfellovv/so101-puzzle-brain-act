"""Cross-camera independence and symmetry of the additional decision projection."""

import torch

from brain_act.kit import PartialValue
from brain_act.utility import CalibratedValue
from reference_policy import build
from training.unseen_disengagement import net_state
from training.unseen_grip_data import MODELS
from training.unseen_span import fields


def test_value_equivariance():
    m = CalibratedValue(PartialValue())
    torch.nn.init.normal_(m.confidence.vote[-1].weight)
    x = torch.randn(3, 5, 4, 4).sigmoid()
    h = torch.randn(3, 4, 12)
    perm = [1, 3, 2, 0]
    logits, hidden = m(x, h)
    shuffled, cache = m(x[:, :, perm], h[:, perm])
    torch.testing.assert_close(cache, hidden[:, perm])
    torch.testing.assert_close(shuffled, logits[:, :, [*perm, 4]])


def test_separate_fields():
    if not (MODELS / "u137-package.pt").is_file():
        import pytest

        pytest.skip("install u137-package.pt")
    state = net_state(package_name="u137-package")
    old = state["field"]
    enhanced = torch.cat([old, fields(old)[1]], 1)
    model = build(dict(state, top_field=enhanced))
    assert torch.equal(model.brain.view.field, enhanced)
    assert torch.equal(model.act.attention.field, old)
    assert torch.equal(build(state).brain.view.field, old)
    assert torch.equal(model.brain.view.field[:, : old.shape[1]], old)
    assert enhanced.size(1) == 135 and old.size(1) == 75
