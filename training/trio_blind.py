"""First-decision transfer of a policy frozen before the third set arrived."""

from pathlib import Path

import numpy as np
import torch

from brain_act.kit import load
from evaluate import checksum, write
from library_scene import ROOT, inventory
from pixel_layout import layout
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare
from training.kit_unseen import predict, summarize
from trio_scene import TrioSim

SEED = 47963207
MODEL = "28a0ac884f6dd9c264e6bb921cb95a4bd1e7f596ef260ca0971e873145714d82"
ARCHIVE = "b57116bbc1fa55990f39a2c42fdb97eae1cf2169b6d71c0cf469865677a6539e"


@torch.inference_mode()
def measure():
    prepare()
    weights = OUT / "k30.pt"
    if checksum(weights) != MODEL or checksum(ROOT / "dogs.zip") != ARCHIVE:
        raise ValueError("K35 requires the original unseen test material and policy")
    brain = load(weights).brain
    env = TrioSim()
    rig = RandomMount(env)
    rows = []
    try:
        for i in range(160):
            rng = np.random.default_rng([SEED, i, 7432])
            kit = i % 2
            ids = inventory(rng, kit, (i // 2) % 4)
            novel = np.where(ids // 4 == kit, ids, 8 + ids % 4)
            label = 6 * kit + int(rng.integers(6))
            truth = sorted(int(v % 4) for v in ids if v // 4 == kit)
            layout(env, SEED, i, None)
            rig.vary(SEED, i, shifted=True)
            row = {"index": i, "label": label, "truth": truth}
            for kind, body in [("known", ids), ("novel", novel)]:
                env.bind(body)
                row[kind] = predict(brain, frame(env, "top"), label, truth)
            rows.append(row)
    finally:
        env.close()
    summary = {k: summarize(rows, k) for k in ("known", "novel")}
    summary["changed"] = sum(
        x["known"]["rgb_sha256"] != x["novel"]["rgb_sha256"] for x in rows
    )
    print("before training on dogs", summary, flush=True)
    write(
        Path("experiments/library/results/k35-blind.json"),
        {
            "model": MODEL,
            "archive": ARCHIVE,
            "seed": SEED,
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    measure()
