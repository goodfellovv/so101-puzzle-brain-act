"""One fixed multi-kit policy with independent, offline verification of each lift."""

import argparse
import json
import secrets
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum, write
from library_scene import COMMANDS, inventory
from neural_trial import control_tick
from pixel_layout import layout
from reference_policy import load
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_sources import TrainingSim
from training.unseen_grip_data import MODELS
from training.unseen_mixed import BASE, CARDS, encode_image, tiles

OUT = Path("outputs/unseen/u147")
WEIGHTS = MODELS / "u146.pt"


def schedule(seed):
    tasks = []
    for target in range(4):
        rng = np.random.default_rng([seed, target, 4171])
        others = rng.permutation([i for i in range(4) if i != target])
        counts = rng.permutation([1, 2, 2, 3, 3, 4])
        faces = rng.permutation(6)
        for j in range(6):
            tasks.append([target, int(others[j // 2]), int(faces[j]), int(counts[j])])
    return tasks


def setup(env, rig, seed, i, n):
    ids = inventory(np.random.default_rng([seed, i, 347215]), 0, n)
    env.bind(ids)
    layout(env, seed, i, None)
    rig.vary(seed, i, shifted=True)
    return ids, env.model.actuator_ctrlrange[env._actuators].T


def act(env, net, cmd, bounds, dest):
    state = net.initial()
    frames, steps = [], []
    for _ in range(220):
        state, values = control_tick(env, net, cmd, state, bounds)
        top, wrist, q, event, goal, raw, sent = values
        assert raw.shape == (1, 6) and raw.isfinite().all()
        np.testing.assert_array_equal(
            sent, np.clip(raw[0].numpy().astype(float), *bounds)
        )
        stop = EVENTS[int(event)] == "stop"
        if not stop:
            np.testing.assert_array_equal(env.data.ctrl[env._actuators], sent)
        frames.append([encode_image(x.numpy()) for x in (top, wrist)])
        steps.append(
            np.r_[q[0].numpy(), raw[0].numpy(), sent, int(event), goal[0].numpy()]
        )
        if len(steps) == 1:
            initial = state[0][5][0, 6:].numpy().copy()
        if stop:
            break
    np.savez_compressed(
        dest.with_suffix(".tmp.npz"), hashes=frames, obs=steps, initial=initial
    )
    dest.with_suffix(".tmp.npz").rename(dest)
    print(dest.name, len(steps), "done", flush=True)


def audit(env, ids, face, target, bounds, path):
    from expert.kinematics import has_grasp

    with np.load(path) as f:
        obs, initial = f["obs"], f["initial"]
        assert f["hashes"].shape == (len(obs), 2)
    truth = sorted(int(v) for v in ids if v < 4)
    goal = obs[0, 19:]
    part = int(goal[:4].argmax())
    chosen_matches = np.flatnonzero(ids == part)
    valid = bool(
        len(chosen_matches) == 1
        and goal[4:10].argmax() == face
        and goal[10:14].argmax() == 0
        and goal[14:22].argmax() == part
        and goal[24:].argmax() == target
        and EVENTS[int(obs[0, 18])] != "stop"
    )
    attached = np.zeros(4, dtype=int)
    longest = attached.copy()
    positions = [np.stack([env.data.body(k).xpos for k in CUBES])]
    for row in obs:
        np.testing.assert_array_equal(env.data.qpos[:6].astype(np.float32), row[:6])
        np.testing.assert_array_equal(np.clip(row[6:12], *bounds), row[12:18])
        if EVENTS[int(row[18])] != "stop":
            env.step(row[12:18], render=False, telemetry=False)
        bodies = [env.data.body(k) for k in CUBES]
        positions.append(np.stack([v.xpos for v in bodies]))
        lifted = np.array([v.xpos[2] > 0.055 and has_grasp(env, v) for v in bodies])
        attached = (attached + 1) * lifted
        longest = np.maximum(longest, attached)
    pos = np.stack(positions)
    height = pos[:, :, 2].max(0)
    others = ids != part
    match = bool(valid and longest[~others][0] >= 3 and height[others].max() < 0.045)
    shift = np.linalg.norm(pos[-1] - pos[0], axis=1)
    lift = height - pos[0, :, 2]
    foreign = ids >= 4
    predicted = np.where(initial[:4] > 0.5)[0].tolist()
    k = int(initial[4:].argmax())
    return {
        "kit": target,
        "face": face,
        "truth": truth,
        "predicted": predicted,
        "number": k,
        "inventory": truth == predicted and k == len(truth),
        "goal": part,
        "valid": valid,
        "ids": ids.tolist(),
        "steps": len(obs),
        "longest": longest.tolist(),
        "height_mm": (1000 * height).tolist(),
        "foreign_shift_mm": (shift[foreign] * 1000).tolist(),
        "untouched": bool(
            (lift[foreign] < 0.005).all() and (shift[foreign] <= 0.002).all()
        ),
        "success": match,
        "trace_sha256": checksum(path),
    }


@torch.inference_mode()
def run(verify):
    prepare()
    OUT.mkdir(exist_ok=True, parents=True)
    prereq = json.loads((BASE / "u146-plan.json").read_text())
    cards = [tiles(k) for k in range(4)]
    assert [encode_image(x) for x in cards] == prereq["textures"]
    digest = checksum(WEIGHTS)
    assert digest == prereq["weights"]
    names = COMMANDS + tuple(
        cmd for _, path in CARDS for _, cmd in json.loads(path.read_text())
    )
    plan = BASE / "u147-plan.json"
    if not plan.exists() and not verify:
        seed = secrets.randbits(128)
        write(plan, {"seed": str(seed), "weights": digest, "cases": schedule(seed)})
    meta = json.loads(plan.read_text())
    seed = int(meta["seed"])
    cases = schedule(seed)
    assert meta["weights"] == digest and cases == meta["cases"]
    print("seed", seed, flush=True)
    net = None if verify else load(WEIGHTS)
    env = TrainingSim()
    results = []
    try:
        rig = RandomMount(env)
        for i, (target, other, face, n) in enumerate(cases):
            if not i % 2:
                for slot, key in enumerate((target, other)):
                    substitute(env, slot, key, lambda k, f, side: cards[k][:, f])
            path = OUT / f"{i:02d}.npz"
            ids, bounds = setup(env, rig, seed, i, n)
            if verify:
                row = audit(env, ids, face, target, bounds, path)
                results.append(row)
                print(i, target, face, row["success"], row["untouched"], flush=True)
            elif not path.exists():
                act(env, net, text_input(names[6 * target + face]), bounds, path)
    finally:
        env.close()
    if verify:
        scores = [sum(t["success"] for t in results if t["kit"] == k) for k in range(4)]
        ok = sum(scores) >= 21 and min(scores) >= 5
        print(
            "kit scores",
            scores,
            "inventory",
            sum(r["inventory"] for r in results),
            "untouched",
            sum(r["untouched"] for r in results),
            "passed",
            ok,
            flush=True,
        )
        write(
            BASE / "u147-check.json",
            dict(**meta, passed=ok, scores=scores, trials=results),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
