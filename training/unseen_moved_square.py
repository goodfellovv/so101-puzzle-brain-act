"""U256. External relocation after the first command. Outside acceptance.

Only the test fixture observes the intervention and knows simulator state.
The brain and both readouts are called by the normal control_tick path.
"""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from corrective_policy import CorrectiveACT
from evaluate import SETTLE_TICKS, checksum
from neural_trial import control_tick
from pixel_layout import layout, set_cubes
from reference_policy import build
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_corrective_act import WEIGHTS
from training.unseen_disengagement import COMMAND, net_state
from training.unseen_grip_data import MODELS
from training.unseen_press import measure
from training.unseen_texture import read
from verify_neural import digest

SEED, FIRST = 32679815, 386742
OUT = Path("outputs/unseen/u256")


def policy(art):
    net = build(net_state(art, "u205-package"))
    act = CorrectiveACT(net.act, net.brain.board.prototype)
    act.visual.load_state_dict(read(MODELS / "u247.pt"))
    act.correction.load_state_dict(read(MODELS / "u253.pt"))
    net.act = act
    return net.eval()


def change_scene(env, i, selected, site, face):
    rng = np.random.default_rng([SEED, i, 61927])
    delta = rng.uniform(-0.00045, 0.00045, (4, 2))
    theta = rng.uniform(0, np.pi / 2)
    delta[selected] = (
        np.sign(CELL_CENTERS[selected])
        * rng.uniform(0.0021, 0.006)
        * np.array([np.cos(theta), np.sin(theta)])
    )
    yaw = np.deg2rad(rng.uniform(-0.6, 0.6, 4))
    yaw[selected] = np.deg2rad(rng.uniform(-1.3, 1.3))
    set_cubes(env, site + CELL_CENTERS + delta, [face] * 4, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)
    return delta


def episode(env, rig, net, i, path):
    face = i % 6
    env.bind(np.arange(4))
    layout(env, SEED, i, None)
    rig.vary(SEED, i)
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    command = COMMAND if not face else f"Собери узор {face + 1}."
    cmd = text_input(command)
    state = net.initial()
    frames, poses, records, decisions = [], [], [], []
    stopped = False
    used = []
    delta = selected = site = None
    for t in range(480):
        if t == 1:
            delta = change_scene(env, i, selected, site, face)
        poses.append(env.data.qpos.copy())
        state, values = control_tick(env, net, cmd, state, bounds)
        top, wrist, q, event, goal, raw, sent = values
        if not t:
            selected = int(goal[0, :4].argmax())
            site = goal[0, 22:24].numpy().astype(float)
        assert np.array_equal(goal[0, 22:24].numpy(), site)
        active = int(state[1][3][0, net.act.base_width])
        if active:
            used.append(t)
        name = EVENTS[event.item()]
        if name != "continue":
            decisions.append([t, name, int(goal[0, :4].argmax())])
        frames.append([digest(top.numpy()), digest(wrist.numpy())])
        records.append(
            np.r_[
                q[0].numpy(), raw[0].numpy(), sent, int(event), active, goal[0].numpy()
            ]
        )
        assert np.array_equal(sent, np.clip(raw[0].numpy().astype(float), *bounds))
        if name == "stop":
            stopped = True
            break
    for _ in range(SETTLE_TICKS):
        env.advance(telemetry=False)
    mujoco.mj_forward(env.model, env.data)
    ok, err = measure(env, site, face)
    tip = env.data.site("gripperframe").xpos
    home = tip[2] >= 0.09 and np.linalg.norm(tip[:2] - site) >= 0.1
    assert len(poses) == len(records) == len(frames)
    np.savez_compressed(
        path, poses=poses, records=records, sha256=frames, final=env.data.qpos.copy()
    )
    return {
        "i": i,
        "seed": SEED,
        "art": FIRST + i // 3,
        "text": command,
        "cell": selected,
        "delta_mm": None if delta is None else (delta * 1000).tolist(),
        "site": site.tolist(),
        "decisions": decisions,
        "read": used[:1],
        "last": used[-1:],
        "stop": stopped,
        "poses": err.tolist(),
        "home": bool(home),
        "count": int(ok.sum()),
        "ticks": len(records),
        "won": bool(stopped and ok.all() and home and used and len(decisions) == 2),
        "damage": bool(delta is not None and not np.delete(ok, selected).all()),
        "sha256": checksum(path),
    }


@torch.inference_mode()
def main():
    prepare()
    for name, digest_ in WEIGHTS.items():
        assert checksum(MODELS / f"{name}.pt") == digest_
    OUT.mkdir(parents=True, exist_ok=True)
    env = TrainingSim()
    results = []
    try:
        rig = RandomMount(env)
        for j in range(4):
            art = FIRST + j
            env.register(0, art)
            net = policy(art)
            for i in range(3 * j, 3 * j + 3):
                path = OUT / f"{i:02}.npz"
                record = path.with_suffix(".json")
                if not record.exists():
                    d = episode(env, rig, net, i, path)
                    tmp = record.with_suffix(".tmp")
                    tmp.write_text(json.dumps(d, ensure_ascii=False))
                    tmp.rename(record)
                d = json.loads(record.read_text())
                assert d["sha256"] == checksum(path)
                results.append(d)
                print(
                    i,
                    d["cell"],
                    d["read"],
                    d["decisions"],
                    d["count"],
                    d["won"],
                    d["damage"],
                    flush=True,
                )
            del net
    finally:
        env.close()
    wins = sum(r["won"] for r in results)
    harm = sum(r["damage"] for r in results)
    passed = wins >= 10 and harm <= 1
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "weights": WEIGHTS,
                "wins": wins,
                "harm": harm,
                "passed": passed,
                "trials": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print("wins, harm", wins, harm, "passed", passed, flush=True)


if __name__ == "__main__":
    main()
