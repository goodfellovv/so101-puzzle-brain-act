"""Remove an object once. No reference of the intervention enters either network."""

import hashlib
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

PRINT, FOREIGN, SEED, STEP = 713241, 326714, 30189132, 3
OUT = Path("outputs/unseen/u127")


def setup(env, rig, seed=SEED):
    env.bind(np.array([0, 5, 6, 7]))
    env.reset("scatter_0")
    rig.vary(seed, 0, shifted=True)
    set_cubes(env, *sample(seed, 0))
    for k in CUBES:
        env.data.joint(k + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)


def measure(trace):
    delta = (trace[1:] - trace[0])[:, 1:] * 1000
    shift = np.linalg.norm(delta[:, :, :2], axis=2).max(0)
    lift = np.maximum(0, delta[:, :, 2].max(0))
    return {
        "shift_mm": shift.tolist(),
        "lift_mm": lift.tolist(),
        "untouched": bool(np.all(shift <= 2) and np.all(lift < 5)),
    }


def trial(
    env, rig, variant, *, seed=SEED, artwork=PRINT, remove=True, ticks=1600, dest=OUT
):
    net = build(net_state(artwork, variant + "-package"))
    setup(env, rig, seed)
    cmd = text_input(COMMAND)
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    state = net.initial()

    def positions():
        return np.stack([env.data.body(k).xpos for k in CUBES])

    poses = [positions()]
    hashes, observations, events = [], [], []
    for t in range(ticks):
        if remove and t == STEP:
            # Put on the floor under the table, out of sight of both cameras.
            env.data.joint(CUBES[0] + "_free").qpos[2] = -0.730
            mujoco.mj_forward(env.model, env.data)
        state, values = control_tick(env, net, cmd, state, bounds)
        top, wrist, q, event, goal, raw, action = values
        poses.append(positions())
        hashes.append(
            [hashlib.sha256(z.numpy().tobytes()).hexdigest() for z in (top, wrist)]
        )
        observations.append(
            np.r_[q[0].numpy(), raw[0].numpy(), action, int(event), goal[0].numpy()]
        )
        label = EVENTS[int(event)]
        piece = int(goal[0, :4].argmax())
        if not t:
            initial = state[0][5][0, 6:]
            predicted = torch.where(initial[:4] > 0.5)[0].tolist()
            count = int(initial[4:].argmax())
            started = bool(
                predicted == [0]
                and count == 1
                and piece == 0
                and int(goal[0, 24:].argmax()) == 2
                and label != "stop"
            )
        if label != "continue":
            events.append([t, label, None if label == "stop" else piece])
            print(variant, events[-1], flush=True)
        if label == "stop":
            break
    row = dict(
        variant=variant,
        steps=len(observations),
        stopped=label == "stop",
        predicted=predicted,
        count=count,
        started=started,
        decisions=events,
        **measure(np.stack(poses)),
    )
    np.savez_compressed(
        dest / (variant + ".npz"),
        row=json.dumps(row),
        hashes=hashes,
        obs=observations,
        poses=poses,
    )


@torch.inference_mode()
def run():
    prepare()
    OUT.mkdir(exist_ok=True, parents=True)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        env.register(1, FOREIGN)
        for k in ("u120", "u126"):
            if not (OUT / (k + ".npz")).exists():
                trial(env, rig, k)
    finally:
        env.close()
    with np.load(OUT / "u120.npz") as old, np.load(OUT / "u126.npz") as new:
        a, b = [json.loads(str(t["row"])) for t in (old, new)]
        for field in ("hashes", "obs", "poses"):
            np.testing.assert_array_equal(old[field][:STEP], new[field][:STEP])
        passed = bool(
            a["started"]
            and b["started"]
            and b["untouched"]
            and b["stopped"]
            and STEP < b["steps"] < a["steps"]
        )
    summary = {
        "seed": SEED,
        "prints": [PRINT, FOREIGN],
        "removed": STEP,
        "rows": [a, b],
        "passed": passed,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    run()
