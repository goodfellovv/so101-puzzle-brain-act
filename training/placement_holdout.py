"""One independent held-out comparison of cell judgements for K62 and K67."""

import numpy as np
import torch

import placement_policy
from brain_act.kit import load
from evaluate import checksum, write
from training.closed_mount import RandomMount
from training.feedback_trial import HASH, WEIGHT
from training.kit_data import prepare
from training.placement_data import sample
from training.placement_fit import BASE
from training.placement_fit import HASH as OLD
from trio_scene import TrioSim

SEED, SIZE = 3172006463205430317, 720


@torch.inference_mode()
def run():
    assert checksum(BASE) == OLD and checksum(WEIGHT) == HASH
    a = load(BASE).brain
    b = placement_policy.load(WEIGHT).brain
    for name, value in a.state_dict().items():
        if not name.startswith("board.verify."):
            assert torch.equal(value, b.state_dict()[name])
    sim = TrioSim()
    try:
        rig = RandomMount(sim)
        sim.reset("scatter_0")
        cells, truth = [], []
        for i in range(SIZE):
            rgb, state = sample(a, sim, rig, "holdout", i, seed=SEED)
            cells.append(rgb)
            truth.append(state)
    finally:
        sim.close()
    y = torch.tensor(np.asarray(truth)).flatten()
    face = torch.arange(SIZE) % 18
    groups = (face // 6).repeat_interleave(4)
    reference = a.board.prototype.transpose(0, 1)[face]
    data = torch.stack([torch.stack(cells), reference], 2).flatten(0, 1)

    def predict(net):
        return torch.cat([net.board.compare(x) for x in data.split(32)]) > 0

    before, after = predict(a), predict(b)
    labels = ["center", "edge", "offset", "rotation", "empty"]
    details = {}
    for i, key in enumerate(["fruit", "tale", "dog", "all"]):
        batch = {}
        for j, kind in enumerate(labels):
            mask = (y == j) & ((groups == i) if i < 3 else True)
            batch[kind] = {
                "count": int(mask.sum()),
                "k62": int(before[mask].sum()),
                "k67": int(after[mask].sum()),
                "added": int((~before & after & mask).sum()),
                "lost": int((before & ~after & mask).sum()),
            }
        print(key, batch, flush=True)
        details[key] = batch

    def rate(k, model="k67"):
        record = details["all"][k]
        return record[model] / record["count"]

    passed = (
        rate("center") >= 0.94
        and rate("edge") >= 0.85
        and rate("edge") >= rate("edge", "k62") + 0.1
        and rate("offset") <= 0.20
        and rate("empty") <= 0.01
        and rate("rotation") <= rate("rotation", "k62")
    )
    print("gate", passed, flush=True)
    return {"seed": str(SEED), "frames": SIZE, "accepted": details, "passed": passed}


if __name__ == "__main__":
    from pathlib import Path

    prepare()
    write(Path("experiments/library/results/k69.json"), run())
