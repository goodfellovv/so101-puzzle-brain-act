"""U254. Isolated visual ACT test against real wrist observations.

A fixed goal tests the executor independently. No trial here can count
towards the fully autonomous evaluation.
"""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.corrective_policy import CorrectiveACT
from evaluate import checksum
from pixel_layout import set_cubes
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_disengagement import net_state
from training.unseen_grip_data import MODELS
from training.unseen_press import measure
from training.unseen_texture import read
from training.unseen_two_sides import END
from training.unseen_visual_correction import situation

SEED, FIRST = 8327681, 635192
OUT = Path("outputs/unseen/u254")
WEIGHTS = {
    "u205-package": "f125e4ca35bd17007757a361e813d9de6e32b2678d8e1dc30ca0f357222aee6c",
    "u247": "83321481c3ff0f7d37b8b06a77d2576f2a8bad7c658d0c90475a6f3b4cd7482e",
    "u253": "2f0673f99c2abe44d7f0ec14441da46f821e4165cb7b124d0de023676eed6bb9",
}


def actor(art):
    model = build(net_state(art, "u205-package"))
    net = CorrectiveACT(model.act, model.brain.board.prototype)
    net.visual.load_state_dict(read(MODELS / "u247.pt"))
    net.correction.load_state_dict(read(MODELS / "u253.pt"))
    return net.eval()


def setup(env, rig, i, kits):
    ids, site, p, faces, yaw, f, c, k = situation(SEED, i)
    env.bind(ids)
    env.reset("scatter_0")
    rig.vary(SEED, i)
    set_cubes(env, p, faces, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    goal = torch.cat(
        [
            torch.eye(4)[c],
            torch.eye(6)[f],
            torch.eye(4)[0],
            torch.eye(4)[c],
            torch.zeros(4),
            torch.tensor(site).float(),
            torch.eye(kits)[-1],
        ]
    )[None]
    return site, f, c, k, goal


def run_trial(env, rig, act, i):
    site, f, c, k, goal = setup(env, rig, i, len(act.core.memory))
    a, b = act.initial(), act.core.initial()
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    active, difference = [], 0.0
    positive = k < 2
    for t in range(410 if positive else 90):
        frame = env.frames(["wrist"])["wrist"]
        wrist = torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255
        q = torch.tensor(env.data.qpos[env._joint_qpos], dtype=torch.float32)[None]
        raw, a = act(wrist, q, goal, a)
        if not positive:
            baseline, b = act.core(wrist, q, goal, b)
            difference = max(difference, float((raw - baseline).abs().max()))
        assert torch.isfinite(raw).all()
        if a[3][0, act.base_width].item():
            active.append(t)
        env.step(
            np.clip(raw[0].numpy().astype(float), *bounds),
            render=False,
            telemetry=False,
        )
    ok, err = measure(env, site, f)
    home = (
        np.abs(env.data.qpos[:6] - END).max() < 0.02
        and env.data.site("gripperframe").xpos[2] >= 0.09
    )
    return {
        "i": i,
        "k": k,
        "c": c,
        "n": len(active),
        "first": active[:1],
        "last": active[-1:],
        "correct": bool(ok.all() and home),
        "home": bool(home),
        "harm": bool(not np.delete(ok, c).all()),
        "diff": difference,
        "errors": err.tolist(),
    }


@torch.inference_mode()
def main():
    prepare()
    for name, digest in WEIGHTS.items():
        assert checksum(MODELS / f"{name}.pt") == digest
    OUT.mkdir(exist_ok=True, parents=True)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        results = []
        for j in range(4):
            art = FIRST + j
            env.register(0, art)
            a = actor(art)
            for i in range(12 * j, 12 * j + 12):
                path = OUT / f"{i:02}.json"
                if not path.exists():
                    d = run_trial(env, rig, a, i)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(d, ensure_ascii=False))
                    tmp.rename(path)
                d = json.loads(path.read_text())
                results.append(d)
                print(
                    i,
                    d["c"],
                    d["k"],
                    d["first"],
                    d["last"],
                    d["correct"],
                    d["harm"],
                    d["diff"],
                    flush=True,
                )
            del a
    finally:
        env.close()
    yes = [x for x in results if x["k"] < 2]
    no = [x for x in results if x["k"] >= 2]
    assert (len(yes), len(no)) == (16, 32)
    wins = sum(d["correct"] for d in yes)
    home = sum(d["home"] for d in yes)
    harm = sum(d["harm"] for d in yes)
    bad = sum(bool(d["n"] or d["diff"]) for d in no)
    print(
        "wins,home,harm,bad",
        wins,
        home,
        harm,
        bad,
        "passed",
        wins >= 14 and home >= 15 and harm <= 1 and not bad,
        flush=True,
    )


if __name__ == "__main__":
    main()
