"""Estimate generalization to newly simulated obstructed approaches."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.kit_data import prepare
from training.rollin import diagnostics
from training.unseen_grip_data import DATA, MODELS
from training.unseen_obstruction import episode
from training.unseen_stall_memory import History
from training.unseen_texture import read

SEED = 8253416


def first(net, trace):
    z = torch.from_numpy(trace)[None]
    result = net(*z.chunk(3, 2))[0][0].argmax(1)
    ids = result.nonzero().flatten()
    return int(ids[0]) if len(ids) else -1


@torch.inference_mode()
def run():
    prepare()
    net = History().eval()
    net.load_state_dict(read(MODELS / "u96.pt"))
    act = load(MODELS / "u22.pt").act
    out = DATA / "u97.npz"
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    sequences = {}
    records = []
    if out.exists():
        raise FileExistsError(out)
    try:
        for i in range(64):
            for m in (False, True):
                seq, _, jam = episode(env, act, SEED, i, m)
                sequences[f"q{i:02d}_{int(m)}"] = seq
                held = diagnostics(env, 0)[-1]
                records.append([i, int(m), held, jam, len(seq), first(net, seq)])
            if not (i + 1) % 8:
                print(i + 1, "pairs", flush=True)
    finally:
        env.close()
    result = np.asarray(records, dtype=int)
    np.savez(out, **sequences, result=result)
    _, offset, held, jam, _, when = result.T
    valid = (offset == 0) | (held > 0)
    alert = when >= 0
    early = int((alert & (when < 25)).sum())
    recall = int((alert & (when < 160) & (jam > 0)).sum())
    false = int((valid & alert).sum())
    count = int(jam.sum())
    print(
        "held",
        int(held.sum()),
        "valid",
        int(valid.sum()),
        "jam",
        count,
        "detected",
        recall,
        "false",
        false,
        "early",
        early,
        "other alerts",
        int((alert & ~valid & (jam == 0)).sum()),
        flush=True,
    )
    print(
        "passed",
        count >= 10 and recall >= 0.85 * count and not false and not early,
        flush=True,
    )


if __name__ == "__main__":
    run()
