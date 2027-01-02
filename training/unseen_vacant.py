"""U258. Safety test with one vacant cell and the requested piece far away."""

import numpy as np
import torch

from corrective_policy import SquareEvidence
from evaluate import checksum
from pixel_layout import sample
from sim import CELL_CENTERS
from training.kit_data import prepare
from training.unseen_corrective_act import WEIGHTS
from training.unseen_texture import read
from training.unseen_two_sides import example
from training.unseen_visual_correction import PATH, data, extract


def vacant(seed, i):
    c, site, p, f, yaw = example(seed, i)
    rng = np.random.default_rng([seed, i, 68307])
    faces = np.full(4, f)
    missing = (i // 4) % 2
    if missing:
        faces[c] = (int(f) + int(rng.integers(1, 6))) % 6
    target = site + np.asarray(CELL_CENTERS[c])
    for j in range(50):
        pos, _, rot = sample(seed, i * 50 + j)
        valid = (np.linalg.norm(pos - target, axis=-1) >= 0.085) & (
            np.linalg.norm(pos[:, None] - np.delete(p, c, axis=0), axis=-1).min(-1)
            > 0.065
        )
        if valid.any():
            a = int(valid.argmax())
            p[c], yaw[c] = pos[a], rot[a]
            return np.arange(4), site, p, faces, yaw, f, c, missing
    raise AssertionError("Could not place fourth part")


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
