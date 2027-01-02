"""Offline U259 regression test of the actuator from U196/03. No training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from brain_act.corrective_policy import CorrectiveACT, ObservedSquare
from evaluate import checksum
from library_series import protocol
from library_trial import arrange
from reference_policy import load
from sim import CUBES
from training.kit_data import prepare
from training.unseen_corrective_act import WEIGHTS
from training.unseen_grip_data import MODELS
from training.unseen_texture import read
from verify_neural import digest

PROJECT = Path("experiments/unseen/u196")
SAMPLE = 3
START = 3486


def target(log, t):
    p, f, y, c = log["goal"][t]
    return torch.cat(
        [
            torch.eye(4)[p],
            torch.eye(6)[f],
            torch.eye(4)[y],
            torch.eye(8)[c],
            torch.from_numpy(log["site"][t]).float(),
            torch.from_numpy(log["collection"]).float(),
        ]
    )[None]


def replay(act, env, log, plan):
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    task, _, _ = arrange(env, int(plan["seed"]), SAMPLE, *plan["cases"][SAMPLE])
    data = json.loads((PROJECT / "results.json").read_text())["trials"][SAMPLE]
    starts = {t: target(log, t) for t, _, g in data["decisions"] if g is not None}
    assert sorted(starts) == [0, 880, 2323, START]
    state = act.initial()
    qpos, hashes, raw, recorded = map(
        log.__getitem__, ("qpos", "sha256", "raw", "action")
    )
    idx = int(np.where(task.ids % 4 == 2)[0][0])
    observed = 0
    first = None
    checked = 0
    activation = []
    anchor = None
    begin = goal = None
    for t in range(START + 410):
        if t in starts:
            begin = t
            goal = starts[t]
            state = act.initial()[:6] + state[6:]
        if first is None:
            np.testing.assert_array_equal(env.data.qpos, qpos[t])
        if t == START:
            anchor = env.data.qpos[6:].reshape(4, 7)[:, :3].copy()
        if t < START and t - begin >= 55:
            # Historical physics only, before the isolated ACT trial.
            env.step(recorded[t], render=False, telemetry=False)
            continue
        rgb = env.frames(["wrist"])["wrist"]
        if first is None:
            assert digest(rgb) == hashes[t, 1], t
            checked += 1
        wrist = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        angles = torch.tensor(env.data.qpos[env._joint_qpos], dtype=torch.float32)[None]
        pred, state = act(wrist, angles, goal, state)
        if state[3][0, act.base_width]:
            activation.append(t)
        if first is None:
            if not np.array_equal(pred[0].numpy(), raw[t]):
                assert t >= START and activation and activation[-1] == t, (
                    t,
                    pred,
                    raw[t],
                )
                first = t
                print(
                    "first route difference", first, raw[t], pred[0].numpy(), flush=True
                )
            else:
                observed += 1
        env.step(
            np.clip(pred[0].numpy().astype(float), *bounds),
            render=False,
            telemetry=False,
        )
    bodies = env.data.qpos[6:].reshape(4, 7)[:, :3]
    change = np.linalg.norm(bodies - anchor, axis=1) * 1000
    print("verified images", checked, "identical commands", observed, flush=True)
    print(
        "active",
        activation[:1],
        activation[-1:],
        "target body",
        CUBES[idx],
        "all shifts mm",
        change.tolist(),
        flush=True,
    )
    print(
        "max neighbour shift",
        np.delete(change, idx).max(),
        "safe",
        first is None and not activation,
        flush=True,
    )


@torch.inference_mode()
def main(guard=False):
    prepare()
    plan = json.loads((PROJECT / "plan.json").read_text())
    weights = MODELS / "u194.pt"
    assert checksum(weights) == plan["frozen"][str(weights)]
    net = load(weights)
    act = CorrectiveACT(net.act, net.brain.board.prototype)
    if guard:
        act.visual = ObservedSquare()
    for module, key in [(act.visual, "u247"), (act.correction, "u253")]:
        p = MODELS / f"{key}.pt"
        assert checksum(p) == WEIGHTS[key]
        state = read(p)
        if guard and key == "u247":
            from training.unseen_present import PATH

            state.update({"presence." + k: v for k, v in read(PATH).items()})
            print("presence", checksum(PATH))
        module.load_state_dict(state)
    (folder,) = Path("outputs/unseen/u196").glob("acceptance-*")
    path = folder / f"{SAMPLE:02}.npz"
    assert (
        checksum(path)
        == json.loads((PROJECT / "results.json").read_text())["trials"][SAMPLE][
            "trace_sha256"
        ]
    )
    env = protocol(plan, weights).environment()
    try:
        with np.load(path) as log:
            replay(act.eval(), env, log, plan)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard", action="store_true")
    main(parser.parse_args().guard)
