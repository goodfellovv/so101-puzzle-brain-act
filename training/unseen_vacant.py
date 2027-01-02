"""U258. Safety test with one vacant cell and the requested piece far away."""

import torch

from brain_act.corrective_policy import SquareEvidence
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_corrective_act import WEIGHTS
from training.unseen_texture import read
from training.unseen_vacant_scene import vacant
from training.unseen_visual_correction import PATH, data, extract


@torch.inference_mode()
def score(net, split="safety"):
    x, p, k = data(split)
    pred = torch.cat(
        [
            net.decide(a, b).argmax(-1)
            for a, b in zip(x.split(32), p.split(32), strict=True)
        ]
    )
    assert len(pred) == 384 and int(k.sum()) == 192
    counts = [int(pred[k == i].sum()) for i in range(2)]
    print("errors by orientation", counts, "passed", not sum(counts), flush=True)


if __name__ == "__main__":
    prepare()
    assert checksum(PATH) == WEIGHTS["u247"]
    extract("safety", scenario=vacant, size=32)
    net = SquareEvidence().eval()
    net.load_state_dict(read(PATH))
    score(net)
