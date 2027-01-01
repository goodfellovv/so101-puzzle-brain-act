"""U203. Matched end-to-end trials with one eligible piece near the reach limit."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.modulation import ModulatedFocus
from brain_act.neural import text_input
from evaluate import checksum, write
from pixel_layout import set_cubes
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.rollin import diagnostics
from training.trio_sources import TrainingSim
from training.unseen_coherence import layout
from training.unseen_disengagement import COMMAND, net_state
from training.unseen_grip_data import MODELS
from training.unseen_mixed_lift import act, audit
from training.unseen_modulation_check import FROZEN, U191
from training.unseen_texture import read

SEED = 9431156
DEST = Path("outputs/unseen/u203")


def setup(env, rig, i):
    k = 8 * i + 4
    y = layout(SEED, k)
    ids = y[:, 4].astype(int) - 4
    ids[3] -= 4
    assert ids.min() == ids[3] and 0 <= ids[3] < 4 and not y[:, 5].any()
    env.bind(ids)
    env.reset("scatter_0")
    rig.vary(SEED, k, shifted=True)
    set_cubes(env, y[:, :2], y[:, 2].astype(int), y[:, 3])
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    return ids, env.model.actuator_ctrlrange[env._actuators].T


def same_observation(paths):
    with np.load(paths[0]) as a, np.load(paths[1]) as b:
        n = min(len(a["obs"]), len(b["obs"]))
        first = np.flatnonzero((a["obs"][:n, 6:12] != b["obs"][:n, 6:12]).any(1))
        same = int(first[0]) if len(first) else n
        assert same > 0
        np.testing.assert_array_equal(a["obs"][:same], b["obs"][:same])
        np.testing.assert_array_equal(a["hashes"][: same + 1], b["hashes"][: same + 1])
        np.testing.assert_array_equal(a["initial"], b["initial"])
        return same


def report(rows):
    by_model = [[r["results"][j] for r in rows] for j in range(2)]
    wins = [sum(t["success"] for t in items) for items in by_model]
    safe = [sum(t["untouched"] for t in items) for items in by_model]
    common = [r for r in rows if all(t["held"] and t["success"] for t in r["results"])]
    medians = (
        [
            float(np.median([abs(r["results"][j]["depth_mm"]) for r in common]))
            for j in range(2)
        ]
        if common
        else []
    )
    gain = (
        wins[1] > wins[0]
        or safe[1] > safe[0]
        or (len(common) >= 8 and medians[1] <= 0.9 * medians[0])
    )
    ok = wins[1] >= max(13, wins[0]) and safe[1] >= safe[0] and gain
    result = {
        "seed": SEED,
        "weights": [U191, FROZEN],
        "lifts": wins,
        "untouched": safe,
        "common": len(common),
        "median": medians,
        "passed": bool(ok),
    }
    print(result, flush=True)
    write(DEST / "summary.json", dict(**result, rows=rows))
    print("passed", bool(ok), flush=True)


@torch.inference_mode()
def run():
    prepare()
    DEST.mkdir(parents=True, exist_ok=True)
    assert not (DEST / "summary.json").exists()
    assert (
        checksum(MODELS / "u191-package.pt") == U191
        and checksum(MODELS / "u193.pt") == FROZEN
    )
    state = torch.random.get_rng_state()
    env = TrainingSim()
    rig = RandomMount(env)
    records = []
    model = base = conditioned = None
    try:
        for i in range(16):
            if i % 4 == 0:
                if i:
                    model = base = conditioned = None
                art = 138800 + i // 4
                torch.random.set_rng_state(state)
                env.register(0, art)
                env.register(1, art + 654781)
                model = build(net_state(art, "u191-package"))
                base = model.act.focus
                conditioned = ModulatedFocus(base, read(MODELS / "u193.pt")).eval()
            face = i % 6
            label = COMMAND if not face else f"Собери узор {face + 1}."
            results, paths = [], []
            for variant, focus in zip(
                ("u191", "u193"), (base, conditioned), strict=True
            ):
                model.act.focus = focus
                ids, bounds = setup(env, rig, i)
                path = DEST / f"{i:02}-{variant}.npz"
                paths.append(path)
                if not path.exists():
                    act(env, model, text_input(label), bounds, path)
                setup(env, rig, i)
                item = audit(env, ids, face, 2, bounds, path)
                d, _, _, held = diagnostics(env, 3)
                item.update(depth_mm=float(d[1]), held=bool(held))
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
                i, "prefix", same, "held", [r["success"] for r in results], flush=True
            )
    finally:
        env.close()
    report(records)


if __name__ == "__main__":
    run()
