"""U314. Check the first goal change on frozen camera histories, outside control."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import checksum

BASE = Path("outputs/unseen")
CACHE = BASE / "u314"


def cases():
    for suite, count, limit in [(207, 5, 1700), (240, 8, 1450)]:
        for i in range(count):
            path = BASE / f"u{suite}/{i:02}.npz"
            row = json.loads(path.with_suffix(".json").read_text())
            assert row["index"] == i and row["trace_sha256"] == checksum(path)
            yield suite, i, limit, row, path, CACHE / f"u{suite}-{i:02}.npy"


def images():
    from training.kit_data import prepare
    from training.unseen_five import cards, encode_image

    prepare()
    CACHE.mkdir(exist_ok=True, parents=True)
    plates = cards()
    plan = json.loads((BASE / "u207/plan.json").read_text())
    assert [encode_image(x) for x in plates] == plan["textures"]
    for k, image in enumerate(plates):
        np.save(CACHE / f"kit-{k}.npy", image)


def frames():
    import mujoco

    from training.closed_mount import RandomMount
    from training.unseen_motion_clips import make, place

    total = 0
    for suite, i, limit, row, path, target in cases():
        seed = int(row["seed"])
        kit = row["case"][0] if suite == 207 else (i + 1) % 5
        slots = np.random.default_rng([seed, i, 2071]).permutation(4)
        mount = row["mount"]
        env = make(np.load(CACHE / f"kit-{kit}.npy")[slots])
        try:
            rig = RandomMount(env)
            rng = np.random.default_rng([seed, i, 5565])
            changed = suite == 207 or i < 6
            xy = rng.uniform(-0.003, 0.003, 2) * changed
            yaw = np.deg2rad(rng.uniform(-0.7, 0.7)) * changed
            assert np.array_equal(xy * 1000, mount["base_mm"])
            assert np.rad2deg(yaw) == mount["yaw_deg"]
            place(env, xy, yaw)
            rig.vary(seed, i, shifted=True)
            with np.load(path) as trace:
                hashes = trace["sha256"][:limit, 0]
                q = trace["qpos"][: len(hashes)]
            patches = np.empty((len(q), 60, 24, 3), dtype=np.uint8)
            for t, pos in enumerate(q):
                env.data.qpos[:] = pos
                mujoco.mj_forward(env.model, env.data)
                rgb = env.frames(["top"])["top"]
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == hashes[t], (
                    suite,
                    i,
                    t,
                )
                patches[t] = rgb[1::4, 1:97:4]
            np.save(target, patches)
            total += len(q)
            print(suite, i, "matched", len(q), checksum(target), flush=True)
        finally:
            env.close()
    print("verified images", total, flush=True)


def first_return(q, home, tick):
    """Distinguish a correct initial return from a detection one attempt too late."""
    if tick is None:
        return False
    d = np.abs(q[: tick + 1, :5] - home[:5]).max(axis=1)
    far = np.flatnonzero(d > 0.25)
    if not len(far) or d[-1] > 0.05:
        return False
    first = np.flatnonzero(d[far[0] :] <= 0.05)[0] + far[0]
    return bool(far[-1] < first)


def evaluate(gate=None):
    import torch

    from training.unseen_return import measurement
    from training.unseen_temporal_return import load_gate, tokens, written

    with torch.inference_mode():
        _, home, _ = measurement()
        encoder = tokens()
        if gate is None:
            gate = load_gate()
        score = 0
        for suite, i, limit, row, path, target in cases():
            patches = np.load(target)
            with np.load(path) as trace:
                q = trace["qpos"][: len(trace["sha256"][:limit])]
            assert len(q) == len(patches)
            tick = written(encoder, gate, patches)
            good = first_return(q, home, tick)
            prior = row["decisions"][1][0] if len(row["decisions"]) > 1 else None
            print(suite, i, "old", prior, "new", tick, "valid", good, flush=True)
            score += good
        print("verified", score, "passed", score == 13, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("images", "frames", "evaluate"))
    args = p.parse_args()
    {"images": images, "frames": frames, "evaluate": evaluate}[args.job]()
