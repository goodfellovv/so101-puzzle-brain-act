"""Intervene in a separate training environment, never pass intervention state to policy."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import EVENTS, text_input
from library_scene import COMMANDS
from neural_trial import control_tick
from pixel_layout import set_cubes
from reference_policy import build
from reference_setup import names
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_projection import by_command, encode, rows
from training.trio_sources import TrainingSim, printed
from training.unseen_grip_data import MODELS
from training.unseen_side import bank
from training.unseen_texture import read

SEED, PRINT, STEP = 38321641, 940813, 66
COMMAND = "Собери узор."
DEST = Path("outputs/unseen/u101")


def net_state(print_seed=PRINT, package_name="u99-package"):
    package = read(MODELS / f"{package_name}.pt")
    a, b, p = package["projections"]
    core = package["core"]
    images = printed(print_seed)
    x = rows(images)
    cmds = (COMMAND,) + tuple(f"Собери узор {n}." for n in range(2, 7))
    return dict(
        core,
        names=names(COMMANDS + cmds),
        top=torch.cat([core["top"], encode(F.linear(x, a))]),
        hand=torch.cat([core["hand"], encode(F.linear(x, b))]),
        prototypes=torch.cat(
            [core["prototypes"], by_command(F.linear(x, p)).transpose(0, 1)], 1
        ),
        grip=torch.cat([core["grip"], bank(package["side"], images)[None]]),
    )


def setup(env, rig, i):
    rng = np.random.default_rng([SEED, i])
    env.bind(np.arange(4))
    env.reset("scatter_0")
    rig.vary(SEED, i, shifted=True)
    pos = np.array([[0.187, -0.084], [0.204, 0.076], [0.263, -0.019], [0.133, 0.008]])
    yaw = rng.uniform(-0.18, 0.18, 4)
    indices = rng.permutation(4)
    set_cubes(env, pos[indices], rng.integers(6, size=4), yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    return yaw


def observe(env, rig, model, i):
    yaw = setup(env, rig, i)
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    cmd = text_input(COMMAND)
    state = model.initial()
    frames = []
    observations = []
    selected = None
    for t in range(235):
        if t == STEP:
            # One physical disturbance only, with no change to the sensor stream.
            angle = yaw[selected]
            shift = 0.019 * (-1) ** i * np.array([-np.sin(angle), np.cos(angle)])
            env.data.joint(CUBES[selected] + "_free").qpos[:2] += shift
            mujoco.mj_forward(env.model, env.data)
        state, values = control_tick(env, model, cmd, state, bounds)
        top, wrist, q, event, goal, raw, action = values
        if not t:
            selected = int(goal[0, :4].argmax())
        frames.append(
            [hashlib.sha256(z.numpy().tobytes()).hexdigest() for z in (top, wrist)]
        )
        observations.append(
            np.r_[
                q[0].numpy(),
                raw[0].numpy(),
                action,
                int(event),
                int(state[1][0].argmax()),
                int(goal[0, :4].argmax()),
                env.data.site("gripperframe").xpos[2],
                env.data.body(CUBES[selected]).xpos[2],
            ]
        )
        if EVENTS[int(event)] == "stop":
            break
    return np.stack(observations), np.asarray(frames)


def record(env, rig, model, i, name):
    f = DEST / f"{name}-{i}.npz"
    if not f.exists():
        a, b = observe(env, rig, model, i)
        np.savez(f.with_suffix(".tmp.npz"), obs=a, hashes=b)
        f.with_suffix(".tmp.npz").rename(f)
    with np.load(f) as z:
        obs = z["obs"]
        print(name, i, len(obs), obs[0, 20], obs[-1, [5, 19, 21, 22]], flush=True)
        return obs, z["hashes"]


def compare(i, pair):
    (a, old), (b, new) = pair
    n = min(len(a), len(b))
    end = np.flatnonzero((a[:n] != b[:n]).any(1))
    first = int(end[0]) if len(end) else n
    assert first >= STEP
    np.testing.assert_array_equal(old[: min(n, first + 1)], new[: min(n, first + 1)])
    np.testing.assert_array_equal(a[:first, :18], b[:first, :18])
    if first < n:
        assert b[first, 19] == 8 and a[first, 19] != 8
    stalled = (
        len(a) == 235 and np.ptp(a[-12:, :6], axis=0).max() < 0.002 and a[-1, 5] > 0.4
    )
    lifted = a[:, 22].max() > 0.055
    retracted = np.flatnonzero(b[:, 19] == 8)
    next_move = [
        (j, EVENTS[int(v)])
        for j, v in enumerate(b[:, 18])
        if j and EVENTS[int(v)] != "continue"
    ]
    escaped = bool(
        len(retracted)
        and next_move
        and next_move[0][0] > int(retracted[0])
        and b[retracted[-1], 21] > 0.08
    )
    return {
        "index": i,
        "identical_prefix": first,
        "stalled": bool(stalled),
        "lifted": bool(lifted),
        "unchanged": bool(first == n == len(a) == len(b)),
        "escaped": escaped,
        "next_move": next_move,
    }


@torch.inference_mode()
def run():
    prepare()
    DEST.mkdir(parents=True, exist_ok=True)
    state = net_state()
    reference = {k: v for k, v in state.items() if k not in ("resistance", "revision")}
    before = build(reference)
    after = build(state)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        rows = []
        for i in range(4):
            pair = [
                record(env, rig, m, i, key)
                for key, m in [("u78", before), ("u99", after)]
            ]
            info = compare(i, pair)
            print(info, flush=True)
            rows.append(info)
    finally:
        env.close()
    blocked = [r for r in rows if r["stalled"]]
    passed = bool(
        blocked
        and all(r["escaped"] for r in blocked)
        and all(r["unchanged"] for r in rows if r["lifted"])
    )
    (DEST / "summary.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "print": PRINT,
                "perturbation": STEP,
                "rows": rows,
                "passed": passed,
            },
            indent=2,
        )
        + "\n"
    )
    print("passed", passed, flush=True)


if __name__ == "__main__":
    run()
