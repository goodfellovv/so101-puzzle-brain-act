"""U174. Off-policy training bench for lifting a finger off the edge of a cube."""

import mujoco
import numpy as np
import torch

from brain_act.neural import hard
from expert.expert import get_state, set_state
from expert.kinematics import has_grasp
from floating_scene import remove_tape
from pixel_layout import sample, set_cubes
from reference_policy import load
from sim import CUBES, Sim
from training.auto_reference import angles
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_obstruction import proposal


def setup(env, seed, i, rank=None):
    rng = np.random.default_rng([seed, i, 174])
    points, faces, yaw = sample(seed, i)
    # Choose the outer member of the training scatter. The other three are
    # removed to isolate contact with one edge, as in the paired U98 bench.
    distance = np.linalg.norm(points - [0.0388353, 0], axis=1)
    j = distance.argmax() if rank is None else distance.argsort()[rank]
    p, a = points[j], yaw[j]
    axis = a + (i % 2) * np.pi / 2
    delta = (
        rng.uniform(0.010, 0.025)
        * np.array([np.cos(axis), np.sin(axis)])
        * rng.choice([-1, 1])
    )
    env.reset("scatter_0")
    pos = np.array([p, [0.5, 0.1], [0.5, -0.1], [0.5, 0.0]])
    set_cubes(env, pos, faces[[j, 0, 1, 2]], [a, 0, 0, 0])
    env.data.qpos[:6] = np.load("data/closed/attention.npy", mmap_mode="r")[752, 7:13]
    mujoco.mj_forward(env.model, env.data)
    return p - delta, a + np.deg2rad(rng.uniform(-12, 12))


def tick(env, act, limits, q, chunk, state, pose):
    target = pose @ chunk
    env.step(
        np.clip(target[0].numpy().astype(float), *limits), render=False, telemetry=False
    )
    next_q = angles(env)
    follow, refresh, _ = act.servo(state, target, q, next_q)
    return target, next_q, follow, refresh


def begin(env, act, limits, seed, i, rank=None):
    p, a = setup(env, seed, i, rank)
    q = angles(env)
    option, chunk = proposal(act, p, a, q)
    state, pose = act.servo.select(torch.zeros(1, 48), torch.ones(1, 1), option)
    memory = None
    for t in range(180):
        target, next_q, follow, refresh = tick(env, act, limits, q, chunk, state, pose)
        signal, memory = act.history(
            target[:, None], q[:, None], next_q[:, None], memory
        )
        q = next_q
        blocked = hard(signal[:, 0])[:, 1:]
        if blocked.item():
            candidate, update = act.revision(option, option, refresh, blocked)
            assert int(candidate.argmax()) == 8 and int(update.argmax()) == 1
            return get_state(env), t
        if refresh.item():
            return None
        state, pose = act.servo.select(follow, refresh, option)
    return None


def retract(env, act, limits, snap):
    set_state(env, snap)
    q = angles(env)
    option = torch.eye(10)[8:9]
    state, pose = act.servo.select(torch.zeros(1, 48), torch.ones(1, 1), option)
    zero = q.new_zeros(1, 3)
    latent = act.condition(
        option,
        torch.eye(10)[1:2],
        q,
        zero,
        zero,
        zero[:, :1],
        zero[:, :2],
        torch.eye(4)[:1],
    )
    chunk = act.decoder.queries(latent).view(-1, 6)
    body = env.data.body(CUBES[0])
    pos = body.xpos.copy()
    peak, held, shift = 0.0, 0.0, 0.0
    records = []
    for t in range(105):
        target, q, follow, refresh = tick(env, act, limits, q, chunk, state, pose)
        records.append([int(pose.argmax()), *target[0].tolist()])
        z = body.xpos[2] * 1000
        peak = max(peak, z)
        if has_grasp(env, body):
            held = max(held, z)
        shift = max(shift, np.linalg.norm(pos[:2] - body.xpos[:2]) * 1000)
        if refresh.item():
            break
        state, pose = act.servo.select(follow, refresh, option)
    done = (
        refresh.item()
        and env.data.site("gripperframe").xpos[2] > 0.08
        and not has_grasp(env, body)
    )
    return np.array([peak, held, shift, int(done), len(records)]), np.array(records)


def metrics(rows):
    _peak, held, shift, done, _ = rows.T
    high = held >= 50
    moved = shift > 35
    return np.array(
        [
            len(rows),
            high.sum(),
            moved.sum(),
            (high | moved).sum(),
            (done == 0).sum(),
            (held > 100).sum(),
        ]
    )


def collect(env, act, seed, n, dest, ranked_from=None):
    assert not dest.exists()
    limits = env.model.actuator_ctrlrange[env._actuators].T
    cases, observed, rowids, codes = [], [], [], []
    for i in range(n):
        rank = i % 4 if ranked_from is not None and i >= ranked_from else None
        trigger = begin(env, act, limits, seed, i, rank)
        if trigger is not None:
            snap, t = trigger
            stats, record = retract(env, act, limits, snap)
            cases.append(snap)
            observed.append(stats)
            rowids.append([i, t])
            codes.append(record)
        if (i + 1) % 16 == 0:
            print(
                "attempts",
                i + 1,
                "jam, held, moved, any, incomplete, >100mm",
                metrics(np.array(observed).reshape(-1, 5)),
                flush=True,
            )
            np.savez(
                dest.with_suffix(".tmp.npz"),
                snap=cases,
                outcome=observed,
                indices=rowids,
                **{f"actions{j}": v for j, v in enumerate(codes)},
            )
    dest.with_suffix(".tmp.npz").rename(dest)
    return np.array(observed).reshape(-1, 5)


@torch.inference_mode()
def run():
    prepare()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    act = load(MODELS / "u146.pt").act
    try:
        summary = metrics(collect(env, act, 58631076, 96, DATA / "u174.npz"))
        n, held, moved, *_ = summary
        print("passed", bool(n >= 12 and (held > 0 or moved >= 3)), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    run()
