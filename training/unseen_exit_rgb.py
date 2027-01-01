"""U184. Physically compare models with the same disturbance and live RGB streams."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum
from neural_trial import control_tick
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_disengagement import COMMAND, PRINT, SEED, STEP, net_state, setup
from training.unseen_exit import metrics
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

OUT = Path("outputs/unseen/u184")
BASE = "8f809387b4cb0c3b632397d397f5757a5da5bf4183bf410ab4fc7151274834ed"
KEY = "act.decoder.queries.weight"


def winning_projection():
    before, after = np.load(DATA / "u176.npy")
    a, b = metrics(before), metrics(after)
    assert a[2] == 30 and b[2] == 18 and b[1] <= a[1] and not b[5] and b[4] <= a[4]
    variant = "u175"
    other = DATA / "u178.npy"
    if other.exists():
        from training.unseen_exit_clear import completed

        old, new = np.load(other)
        x, y = metrics(old[:, :5]), metrics(new[:, :5])
        if (
            y[1] <= x[1]
            and not y[5]
            and y[2] * a[2] < x[2] * b[2]
            and np.all(completed(new)[completed(old)])
        ):
            variant = "u177"
    return variant


def choice(wide=False):
    name = "u186" if wide else winning_projection()
    assert checksum(MODELS / "u137-package.pt") == BASE
    before = net_state(PRINT, "u137-package")
    layer = read(MODELS / (name + ".pt"))
    source = before["base"][KEY]
    assert source.shape == layer.shape and not torch.equal(source, layer)
    after = dict(before, base={**before["base"], KEY: layer})
    models = [build(state) for state in [before, after]]
    a, b = [m.state_dict() for m in models]
    assert [k for k in a if not torch.equal(a[k], b[k])] == [KEY]
    return name, models


def simulate(env, rig, model, i, path):
    yaw = setup(env, rig, i)
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    cmd = text_input(COMMAND)
    state = model.initial()
    frames, steps, poses = [], [], []
    images = {}
    selected = None
    for t in range(235):
        if t == STEP:
            angle = yaw[selected]
            shift = 0.019 * (-1) ** i * np.array([-np.sin(angle), np.cos(angle)])
            env.data.joint(CUBES[selected] + "_free").qpos[:2] += shift
            mujoco.mj_forward(env.model, env.data)
        state, values = control_tick(env, model, cmd, state, bounds)
        top, wrist, q, event, goal, raw, sent = values
        if not t:
            selected = int(goal[0, :4].argmax())
        np.testing.assert_array_equal(
            sent, np.clip(raw[0].numpy().astype(float), *bounds)
        )
        if EVENTS[int(event)] != "stop":
            np.testing.assert_array_equal(sent, env.data.ctrl[env._actuators])
        if t in (0, 66, 100, 150, 180, 210, 234):
            images[f"top{t}"] = top.numpy()
            images[f"wrist{t}"] = wrist.numpy()
        frames.append(
            [hashlib.sha256(z.numpy().tobytes()).hexdigest() for z in [top, wrist]]
        )
        steps.append(
            np.r_[
                q[0].numpy(),
                raw[0].numpy(),
                sent,
                int(event),
                int(state[1][0].argmax()),
                int(goal[0, :4].argmax()),
                env.data.site("gripperframe").xpos[2],
                goal[0].numpy(),
            ]
        )
        poses.append(env.data.qpos.copy())
        if EVENTS[int(event)] == "stop":
            break
    np.savez_compressed(path, observations=steps, hashes=frames, qpos=poses, **images)


def report(path):
    with np.load(path) as trace:
        obs, images, qpos = [trace[k] for k in ("observations", "hashes", "qpos")]
    chosen = int(obs[0, 20])
    retreat = np.flatnonzero(obs[:, 19] == 8)
    start = int(retreat[0]) if len(retreat) else len(obs)
    more = [
        t
        for t, event in enumerate(obs[:, 18])
        if t > start and EVENTS[int(event)] != "continue"
    ]
    points = qpos[:, 6:].reshape(-1, 4, 7)[:, chosen, :3]
    distance = (
        np.linalg.norm(points[start - 1 :, :2] - points[start - 1, :2], axis=1).max()
        * 1000
    )
    return (
        obs,
        images,
        {
            "start": start,
            "frames": len(obs),
            "shift_mm": float(distance),
            "high_mm": float(1000 * points[:, 2].max()),
            "next_request": more[:1],
            "escaped": bool(len(retreat) and more and obs[retreat[-1], 21] > 0.08),
            "record_sha256": checksum(path),
            "command_sha256": hashlib.sha256(obs[:, 12:18].tobytes()).hexdigest(),
        },
    )


def compare(paths):
    (a, old, x), (b, new, y) = [report(p) for p in paths]
    assert x["start"] == y["start"] and x["start"] > STEP
    s = x["start"]
    np.testing.assert_array_equal(old[: s + 1], new[: s + 1])
    np.testing.assert_array_equal(a[:s], b[:s])
    np.testing.assert_array_equal(a[s : s + 1, :6], b[s : s + 1, :6])
    np.testing.assert_array_equal(a[s : s + 1, 18:21], b[s : s + 1, 18:21])
    if s == len(a):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(old, new)
    changed = not np.array_equal(a, b)
    return {"control": x, "trained": y, "changed": changed}


@torch.inference_mode()
def run(wide=False):
    prepare()
    dest = OUT.with_name("u188") if wide else OUT
    dest.mkdir(exist_ok=True, parents=True)
    name, models = choice(wide)
    print("readout", name, flush=True)
    env = TrainingSim()
    results = []
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        for i in range(4):
            files = []
            for kind, model in zip(["u137", name], models, strict=True):
                path = (OUT if kind == "u137" else dest) / f"{i:02}-{kind}.npz"
                if wide and kind == "u137":
                    info = json.loads((OUT / "summary.json").read_text())
                    assert checksum(path) == info["rows"][i]["control"]["record_sha256"]
                if not path.exists():
                    simulate(env, rig, model, i, path)
                files.append(path)
            row = compare(files)
            results.append(row)
            print(
                i,
                "start",
                row["control"]["start"],
                "changed",
                row["changed"],
                "movement mm",
                *(round(row[k]["shift_mm"], 2) for k in ("control", "trained")),
                "next",
                row["trained"]["next_request"],
                flush=True,
            )
    finally:
        env.close()
    active = [r for r in results if r["changed"]]
    counts = [
        sum(r[k]["shift_mm"] > 35 for r in results) for k in ["control", "trained"]
    ]
    ok = bool(
        active
        and all(
            (not r["control"]["escaped"] or r["trained"]["escaped"])
            and r["trained"]["high_mm"] <= 180
            for r in active
        )
        and counts[1] <= counts[0]
    )
    data = {
        "seed": SEED,
        "art": PRINT,
        "perturbation": STEP,
        "source": BASE,
        "trained": name,
        "sha256": checksum(MODELS / (name + ".pt")),
        "rows": results,
        "large_shifts": counts,
        "passed": ok,
    }
    (dest / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    print("large shifts", counts, "passed", ok, flush=True)


if __name__ == "__main__":
    run()
