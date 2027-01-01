"""Paired first lifts with base and joint perturbations. Never used by a controller."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from neural_trial import control_tick
from pixel_layout import sample, set_cubes
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_disengagement import COMMAND, net_state

PRINT = 3726251
SEED = 492167331
OUT = Path("outputs/unseen/u110")


def configure(env, rig, i, shifted, *, seed=SEED, slots=None):
    rng = np.random.default_rng([seed, i, 5565])
    xy = rng.uniform(-0.003, 0.003, 2) * shifted
    angle = np.deg2rad(rng.uniform(-0.7, 0.7)) * shifted
    delta = np.deg2rad(rng.uniform(-1.2, 1.2, 6)) * shifted
    base = env.model.body("base")
    base.pos[:] = [*xy, 0]
    base.quat[:] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    mujoco.mj_setConst(env.model, env.data)
    if hasattr(env, "bind"):
        env.bind(np.arange(4) if slots is None else slots)
    env.reset("scatter_0")
    rig.vary(seed, i, shifted=True)
    pos, side, turn = sample(seed, i)
    set_cubes(env, pos, side, turn)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    initial = env.data.qpos[:6].copy()
    limits = env.model.jnt_range[:6].T
    env.data.qpos[:6] = np.clip(initial + delta, *limits)
    env.data.ctrl[env._actuators] = env.data.qpos[:6]
    mujoco.mj_forward(env.model, env.data)
    assert np.allclose(env.data.body("base").xpos, base.pos)
    assert np.allclose(env.data.body("base").xquat, base.quat)
    assert np.allclose([env.data.body(k).xpos[:2] for k in CUBES], pos)
    actual = env.data.qpos[:6] - initial
    assert np.max(np.abs(actual)) <= np.deg2rad(1.2) + 1e-8
    return {
        "base_mm": (xy * 1000).tolist(),
        "yaw_deg": float(np.rad2deg(angle)),
        "delta_deg": np.rad2deg(actual).tolist(),
    }


@torch.inference_mode()
def trial(env, rig, net, i, shifted):
    info = configure(env, rig, i, shifted)
    text = COMMAND if i == 0 else f"Собери узор {i + 1}."
    cmd = text_input(text)
    state = net.initial()
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    out = []
    peak = np.zeros(4)
    for j in range(220):
        state, values = control_tick(env, net, cmd, state, bounds)
        _, _, q, event, goal, raw, action = values
        if j == 0:
            piece = int(goal[0, :4].argmax())
            top = int(goal[0, 4:10].argmax())
        heights = np.array([env.data.body(k).xpos[2] for k in CUBES])
        peak = np.maximum(peak, heights)
        out.append(
            np.r_[q.numpy().ravel(), raw.numpy().ravel(), action, int(event), heights]
        )
        if EVENTS[int(event)] == "stop":
            break
    lifted = bool(peak[piece] > 0.055 and np.delete(peak, piece).max() <= 0.045)
    info.update(
        index=i,
        shifted=bool(shifted),
        command=text,
        part=piece,
        face=top,
        steps=len(out),
        peak_mm=(peak * 1000).tolist(),
        lifted=lifted,
    )
    return info, np.array(out)


def run():
    prepare()
    OUT.mkdir(exist_ok=True, parents=True)
    net = build(net_state(PRINT))
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        rows = []
        for i in range(6):
            for shifted in (False, True):
                path = OUT / f"{i}-{int(shifted)}.npz"
                if not path.exists():
                    row, obs = trial(env, rig, net, i, shifted)
                    np.savez(
                        path.with_suffix(".tmp.npz"),
                        row=json.dumps(row, ensure_ascii=False),
                        obs=obs,
                    )
                    path.with_suffix(".tmp.npz").rename(path)
                with np.load(path) as trace:
                    row = json.loads(str(trace["row"]))
                assert row["index"] == i and row["shifted"] == shifted
                assert row["steps"] <= 220
                rows.append(row)
                print(
                    i,
                    shifted,
                    "part",
                    row["part"],
                    "side",
                    row["face"],
                    "peak mm",
                    round(row["peak_mm"][row["part"]], 2),
                    "lifted",
                    row["lifted"],
                    flush=True,
                )
        base = np.array([r["lifted"] for r in rows[::2]])
        altered = np.array([r["lifted"] for r in rows[1::2]])
        lost = int((base & ~altered).sum())
        ok = bool(base.sum() >= 5 and altered.sum() >= 5 and lost <= 1)
        result = {
            "seed": SEED,
            "print_seed": PRINT,
            "original": int(base.sum()),
            "shifted": int(altered.sum()),
            "lost": lost,
            "passed": ok,
            "trials": rows,
        }
        (OUT / "summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        print(
            "original",
            base.sum(),
            "shifted",
            altered.sum(),
            "lost",
            lost,
            "passed",
            ok,
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    run()
