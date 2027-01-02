"""U220. Compare two direct ACT projections on the same distant printed pieces."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum, write
from pixel_layout import sample, set_cubes
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_approach import check, keys
from training.unseen_disengagement import COMMAND, net_state
from training.unseen_edge_lift import same_observation
from training.unseen_extension import passed
from training.unseen_grip_data import MODELS
from training.unseen_mixed_lift import act, audit
from training.unseen_texture import read

SEED = 97307562
DEST = Path("outputs/unseen/u220")
BASE = "f125e4ca35bd17007757a361e813d9de6e32b2678d8e1dc30ca0f357222aee6c"
WEIGHT = "0c3b1dece9bbacb48c132ddaf34ef2274e363307d53241bf996635bf456b8df1"


def setup(env, rig, i, seed=SEED):
    xy, faces, turns = sample(seed, i)
    rng = np.random.default_rng([seed, i, 124])
    ids = rng.permutation(4) + 4
    idx = int(np.linalg.norm(xy - [0.0388353, 0], axis=1).argmax())
    ids[idx] -= 4
    env.bind(ids)
    env.reset("scatter_0")
    rig.vary(seed, i, shifted=True)
    set_cubes(env, xy, faces, turns)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    return ids, env.model.actuator_ctrlrange[env._actuators].T, idx


def early(env, bounds, idx, path):
    with np.load(path) as f:
        rows = f["obs"][:99]
    body = env.data.body(CUBES[idx])
    p = body.xpos[:2].copy()
    shift = 0.0
    for row in rows:
        np.testing.assert_array_equal(env.data.qpos[:6].astype(np.float32), row[:6])
        np.testing.assert_array_equal(np.clip(row[6:12], *bounds), row[12:18])
        if EVENTS[int(row[18])] == "stop":
            break
        env.step(row[12:18], render=False, telemetry=False)
        shift = max(shift, float(np.linalg.norm(body.xpos[:2] - p) * 1000))
    return shift


def report(rows, dest=DEST, seed=SEED, weight=WEIGHT, clearance=False):
    results = [[r["results"][j] for r in rows] for j in (0, 1)]
    won = [sum(x["success"] for x in group) for group in results]
    safe = [sum(x["untouched"] for x in group) for group in results]
    common = [i for i in range(len(rows)) if all(g[i]["success"] for g in results)]
    drift = [sum(g[i]["early_mm"] for i in common) for g in results]
    gain = (
        won[1] > won[0]
        or safe[1] > safe[0]
        or (drift[0] >= 2 and drift[1] <= 0.75 * drift[0])
    )
    success = won[1] >= max(13, won[0]) and safe[1] >= safe[0] and gain
    if clearance:
        success = won[1] >= max(13, won[0]) and safe[1] > safe[0]
    result = {
        "seed": seed,
        "weights": [BASE, weight],
        "lifts": won,
        "untouched": safe,
        "common": len(common),
        "early_mm": drift,
        "passed": bool(success),
    }
    print(result, flush=True)
    write(dest / "summary.json", dict(**result, trials=rows))
    print("passed", bool(success), flush=True)


@torch.inference_mode()
def run(clearance=False):
    prepare()
    if clearance:
        from training.unseen_clearance import MODEL
        from training.unseen_clearance import keys as projection_keys

        assert all(passed(k) for k in ("u234", "u235"))
        label_id, weight = "u234", checksum(MODEL)
        assert weight in Path("experiments/unseen/results/u234.log").read_text()
        seed, first, dest = 65409185, 716390, Path("outputs/unseen/u236")
    else:
        assert passed("u217") and passed("u216")
        label_id, weight, projection_keys = "u216", WEIGHT, keys
        seed, first, dest = SEED, 836801, DEST
    matrix_path = MODELS / f"{label_id}.pt"
    assert (
        checksum(MODELS / "u205-package.pt") == BASE and checksum(matrix_path) == weight
    )
    dest.mkdir(exist_ok=True, parents=True)
    assert not (dest / "summary.json").exists()
    env = TrainingSim()
    rig = RandomMount(env)
    records = []
    model = None
    state = torch.random.get_rng_state()
    try:
        for i in range(16):
            if i % 4 == 0:
                model = None
                art = first + i // 4
                torch.random.set_rng_state(state)
                env.register(0, art)
                env.register(1, art + 654781)
                model = build(net_state(art, "u205-package"))
                baseline = model.act.decoder.queries.weight.clone()
                alternative = read(matrix_path)
                check(baseline, alternative, projection_keys())
            face = i % 6
            label = COMMAND if not face else f"Собери узор {face + 1}."
            results, paths = [], []
            for variant, matrix in (("u205", baseline), (label_id, alternative)):
                model.act.decoder.queries.weight.copy_(matrix)
                ids, bounds, j = setup(env, rig, i, seed)
                path = dest / f"{i:02}-{variant}.npz"
                paths.append(path)
                if not path.exists():
                    act(env, model, text_input(label), bounds, path)
                setup(env, rig, i, seed)
                item = audit(env, ids, face, 2, bounds, path)
                setup(env, rig, i, seed)
                item["early_mm"] = early(env, bounds, j, path)
                results.append(item)
            same = same_observation(paths)
            entry = {
                "index": i,
                "art": art,
                "command": label,
                "prefix": same,
                "results": results,
            }
            records.append(entry)
            print(
                i,
                "prefix",
                same,
                "held",
                [r["success"] for r in results],
                "drift",
                [round(r["early_mm"], 2) for r in results],
                flush=True,
            )
    finally:
        env.close()
    report(records, dest, seed, weight, clearance)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--clearance", action="store_true")
    run(p.parse_args().clearance)
