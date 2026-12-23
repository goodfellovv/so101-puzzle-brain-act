"""Sensor ACT skill tests from held states. Simulation labels only for reset/scoring."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.closed import load_motor
from expert.expert import set_state
from floating_scene import remove_tape
from pixel_render import PixelSim
from sim import CELL_CENTERS, CUBES
from training.auto_reference import DATA as RECORDS
from training.auto_reference import angles, image, scene, step, target
from training.closed_data import DATA, OUT, RandomMount, prepare
from training.closed_order import distribution
from training.float_dynamics import states
from training.float_teacher import BOUNDS, measure, populate
from training.rollin import diagnostics
from training.train_brain import BASES, TRANSFORMS, Z


def setup_turn(s, hidden, i):
    record = np.load(RECORDS / f"held{i}.npz")
    set_state(s, record["physics"])
    hidden[0][0, 1] = 1
    hidden[-1].copy_(torch.from_numpy(record["mode"]))
    _, _, r, held = diagnostics(s, i % 4)
    assert held
    return r


def setup_drop(s, hidden, goal, seed, i, revised=False):
    c = i % 4
    rng = np.random.default_rng([seed, i])
    code = rng.choice(distribution(np.load(DATA / "order.npy") if revised else None)[c])
    grip = (code // 3) % 3
    states_ = [x for j, last, x in states() if j == c and last == grip]
    site = rng.uniform(*BOUNDS)
    goal[0, -2:] = torch.from_numpy(site)
    populate(s, states_[rng.integers(len(states_))], c, site)
    for j in range(c):
        q = s.data.joint(CUBES[j] + "_free").qpos
        q[:2] += (np.sign(CELL_CENTERS[j]) * 0.46 + rng.normal(size=2) * 0.38) * 0.001
    # Change which side carries the requested drawing without changing the box.
    _, _, r, held = diagnostics(s, c)
    assert held
    rel = np.linalg.matrix_power(Z, 1 - code % 3) @ BASES[i % 6].T
    body = s.data.body(CUBES[c])
    mat = body.xmat.reshape(3, 3) @ r.T @ rel
    mujoco.mju_mat2Quat(s.data.joint(CUBES[c] + "_free").qpos[3:], mat.ravel())
    hidden[0][0, 2 + grip] = 1
    return code


@torch.inference_mode()
def run(name, stage, seed, count, start_index):
    prepare()
    net = load_motor(OUT / f"{name}.pt")
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    directory = Path("outputs/closed") / f"{name}-{stage}-{seed}"
    directory.mkdir(exist_ok=True, parents=True)
    total = 0
    start = time.monotonic()
    try:
        for i in range(start_index, start_index + count):
            scene(s, rig, seed, i)
            rig.vary(seed, i, shifted=i % 2 == 0)
            goal = target(i)
            hidden = net.initial()
            hidden[7][:, :6] = net.adapt.encode(image(s))
            hidden[7][:, 6] = 1
            if stage == "flip":
                before = setup_turn(s, hidden, i)
            else:
                code = setup_drop(
                    s, hidden, goal, seed, i, name != "feedback" and seed != 882411
                )
            mujoco.mj_forward(s.model, s.data)
            rows = []
            for t in range(380 if stage == "flip" else 240):
                q = angles(s)
                a, hidden = net(image(s), q, goal, hidden)
                action = int(hidden[0].argmax())
                key = int(hidden[1].argmax())
                rows.append(np.r_[q[0], a[0], action, key, hidden[2][0]])
                if not t:
                    initial = action
                    first = key
                elif action != initial or key == first and t > 1:
                    break
                step(s, a)
            np.save(directory / f"{i:02}.npy", rows)
            if stage == "flip":
                _, _, after, held = diagnostics(s, i % 4)
                ok = (
                    held
                    and 2 <= initial < 5
                    and np.array_equal(after, TRANSFORMS[initial - 2] @ before)
                    and t < 379
                )
                print(
                    "action",
                    initial,
                    "held",
                    held,
                    "next",
                    action,
                    "focus",
                    key,
                    "jaw",
                    float(q[0, -1]),
                )
            else:
                site = goal[0, -2:].numpy()
                ok, stats = measure(s, i % 4, site, i % 6, 0)
                safe = all(measure(s, j, site, 0, 0)[0] for j in range(i % 4))
                ok = ok and safe and action == 9
                print(
                    "code",
                    code,
                    "action",
                    initial,
                    "next",
                    action,
                    "errors mm/deg",
                    np.round(stats, 3),
                    "neighbors",
                    safe,
                )
            total += int(ok)
            print(
                "trial",
                i,
                "ticks",
                t,
                "success",
                ok,
                "total",
                total,
                "of",
                i - start_index + 1,
                "s",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            if i - start_index + 1 - total >= 2:
                break
    finally:
        s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("stage", choices=["flip", "drop"])
    p.add_argument("--seed", type=int, default=711345)
    p.add_argument("--start", type=int, default=0, dest="start_index")
    p.add_argument("--count", type=int, default=8)
    run(**vars(p.parse_args()))
