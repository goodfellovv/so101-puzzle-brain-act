"""Offline U65 pilot on paired regrasp examples. No runtime policy code."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_open import unladen
from training.unseen_pace import execute


def compact():
    tokens, available = unladen()
    ids = np.where(available.all(0))[0]
    segments = np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
    drop = np.concatenate([a[1:-1:2] for a in segments])
    return torch.tensor(np.delete(tokens, drop))


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u65.npy"
    if dest.exists():
        raise FileExistsError(dest)
    base = np.load(DATA / "u52.npy")[:, 0]
    assert len(base) == 48 and base[:, 0].all()
    labels = compact()
    print("shorter", len(labels), flush=True)
    act = load(MODELS / "u22.pt").act
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    rng = np.random.default_rng(576022)
    rows = []
    limit = np.quantile(base[:, 2], 0.95) + 0.15
    try:
        with np.load("data/D040.npz") as archive:
            indices = rng.permutation(np.flatnonzero(archive["meta"][:, 1] != 9))[:16]
            print("indices", indices, flush=True)
            for i in indices:
                inputs = (archive["meta"][i], archive["states"][i])
                for turn in range(3):
                    a = base[len(rows)]
                    b = execute(env, act, inputs, turn, labels)
                    rows.append([a, b])
                    np.save(dest, rows)
                    if len(rows) % 6 == 0:
                        print(len(rows), "pairs", np.mean(rows, 0).round(3), flush=True)
                    # Optimistic lower bound on the final 95th percentile.
                    expected = np.zeros(48)
                    expected[: len(rows)] = np.array(rows)[:, 1, 2]
                    if not b[0] or np.quantile(expected, 0.95) > limit:
                        print(
                            "first failure", i, turn, a, b, "passed False", flush=True
                        )
                        return
    finally:
        env.close()
    records = np.asarray(rows)
    time = records[..., 1].mean(0)
    offset = np.quantile(records[..., 2], 0.95, 0)
    print(
        "duration",
        time,
        "offset p95",
        offset,
        "passed",
        time[1] <= 0.96 * time[0] and offset[1] <= limit,
        flush=True,
    )


if __name__ == "__main__":
    run()
