"""Fresh placement-only test on the three collections with a locked model."""

import numpy as np
import torch

from evaluate import checksum, write
from reference_policy import load
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.placement_data import sample
from training.trio_cells import references
from training.trio_reference import prints
from training.unseen_consensus import combine, configure
from training.unseen_grip_data import DATA, MODELS
from trio_scene import TrioSim

SEED, SIZE = 640697354, 360
DIGEST = "10343fbe3a09ccc4616d8c3b12a6f280e11495a6725eef26620cefed638a6b8c"


@torch.inference_mode()
def run():
    prepare()
    path = DATA / "u21c-holdout.pt"
    assert not path.exists()
    frozen = MODELS / "u21c.pt"
    assert checksum(frozen) == DIGEST
    before, after = configure(), combine(configure())
    after.judge.load_state_dict(torch.load(frozen, weights_only=True))
    ref = references(torch.cat([prints(i) for i in range(3)]))
    b = load(MODELS / "u14.pt").brain
    sim = TrioSim()
    try:
        rig = RandomMount(sim)
        sim.reset("scatter_0")
        cells, truth = [], []
        for i in range(SIZE):
            rgb, state = sample(b, sim, rig, "holdout", i, seed=SEED)
            cells.append(rgb)
            truth.append(state)
            if (i + 1) % 90 == 0:
                print(i + 1, "frames", flush=True)
    finally:
        sim.close()
    y = torch.tensor(np.asarray(truth)).flatten()
    face = torch.arange(SIZE) % 18
    paired = torch.stack([torch.stack(cells), ref[face]], 2).flatten(0, 1)
    torch.save((paired, y), path)

    def judge(net):
        scores = []
        for batch in paired.split(24):
            a, c = batch.unbind(1)
            scores.append(net(torch.cat([a, c, 4 * (a - c)], 1)))
        hits = torch.cat(scores).flatten() > 0
        return int((hits != (y < 2)).sum()), [
            float(hits[y == i].float().mean()) for i in range(5)
        ]

    old, new = judge(before), judge(after)
    center, edge, offset, _, empty = new[1]
    passed = (
        new[0] < old[0]
        and center >= 0.98
        and edge >= 0.87
        and offset <= 0.2
        and empty <= 0.01
    )
    print(
        "counts",
        y.bincount().tolist(),
        "old",
        old,
        "new",
        new,
        "passed",
        passed,
        flush=True,
    )
    write(
        DATA / "u21c-holdout.json",
        {
            "seed": SEED,
            "frames": SIZE,
            "model": DIGEST,
            "data": checksum(path),
            "count": y.bincount().tolist(),
            "base": old,
            "proposed": new,
            "passed": passed,
        },
    )


if __name__ == "__main__":
    run()
