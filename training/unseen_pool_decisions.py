"""U202. Couple two-scale evidence to the frozen recurrent decision network."""

import torch

from brain_act.evidence_pool import EvidencePool
from evaluate import checksum
from reference_policy import build
from training.kit_data import prepare
from training.unseen_disengagement import PRINT, net_state
from training.unseen_grip_data import DATA
from training.unseen_pool import MODEL
from training.unseen_texture import read
from training.unseen_utility import metric


@torch.inference_mode()
def run():
    prepare()
    assert (
        checksum(MODEL)
        == "4e053f2d15617b6c013be96efd85451e22bf5aa0a58bbe8a9980e3adcd6a3efc"
    )
    head = EvidencePool()
    head.load_state_dict(read(MODEL))
    model = build(net_state(PRINT, "u191-package"))
    x, truth = read(DATA / "u201.pt")
    assert truth.shape == (600, 4)
    a, b = [
        metric(model.brain.outcome, logits.sigmoid(), truth)
        for logits in (x[:, :, 0], head(x))
    ]
    print("3000 histories, incorrect, full, empty, foreign", a, b)
    ok = b[0] <= 0.9 * a[0] and all(y <= x for x, y in zip(a[1:], b[1:], strict=True))
    print("passed", ok, flush=True)


if __name__ == "__main__":
    run()
