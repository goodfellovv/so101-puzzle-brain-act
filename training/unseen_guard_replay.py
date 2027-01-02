"""U267. Exact counterexample regression in two passes to limit RAM.

Only the audit reads saved observations, goals, and actions. The ACT is called
as a pure function of wrist RGB, q, goal and memory. No trajectory is executed
on a robot. All original actions have already passed MuJoCo replay.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/unseen/u267")
PROJECT = Path("experiments/unseen/u196")
SAMPLE = 3
START = 3486


def trace():
    (folder,) = Path("outputs/unseen/u196").glob("acceptance-*")
    src = folder / f"{SAMPLE:02}.npz"
    item = json.loads((PROJECT / "results.json").read_text())["trials"][SAMPLE]
    assert json.loads((PROJECT / "verified.json").read_text())["replayed"] == 10
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == item["trace_sha256"]
    return src, item


def ticks(item):
    starts = [t for t, _, g in item["decisions"] if g is not None]
    assert starts == [0, 880, 2323, START]
    return [t + j for t in starts for j in range(410 if t == START else 55)]


def frames():
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from sim import CUBES
    from training.closed_mount import RandomMount

    src, item = trace()
    ids = [c["identity"] for c in item["cards"]]
    assert set(ids) == set(range(4))
    with np.load(src) as z:
        q, sha = z["qpos"], z["sha256"]
    env = PixelSim()
    ROOT.mkdir(exist_ok=True, parents=True)
    try:
        remove_tape(env)
        plates = np.array(
            [[env.model.geom(f"{k}_face_{f}").id for f in range(6)] for k in CUBES]
        )
        env.model.geom_matid[plates] = env.model.geom_matid[plates][ids]
        env.reset("scatter_0")
        RandomMount(env).vary(int(item["seed"]), SAMPLE)
        for t in ticks(item):
            f = ROOT / f"{t:04}.rgb"
            if f.exists():
                assert hashlib.sha256(f.read_bytes()).hexdigest() == sha[t, 1]
                continue
            env.data.qpos[:] = q[t]
            mujoco.mj_forward(env.model, env.data)
            rgb = env.frames(["wrist"])["wrist"]
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == sha[t, 1], t
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(rgb.tobytes())
            tmp.rename(f)
        print("matched images", len(ticks(item)), flush=True)
    finally:
        env.close()


def check():
    import torch

    from brain_act.corrective_policy import CorrectiveACT
    from evaluate import checksum
    from reference_policy import load
    from training.kit_data import prepare
    from training.unseen_corrective_act import WEIGHTS
    from training.unseen_fruit_guard import BASE, guarded
    from training.unseen_grip_data import MODELS
    from training.unseen_texture import read
    from training.unseen_vacant_replay import target

    prepare()
    src, item = trace()
    assert checksum(MODELS / "u194.pt") == BASE
    assert checksum(MODELS / "u253.pt") == WEIGHTS["u253"]
    net = load(MODELS / "u194.pt")
    a = CorrectiveACT(net.act, net.brain.board.prototype)
    a.correction.load_state_dict(read(MODELS / "u253.pt"), assign=True)
    a.visual = guarded()
    a.eval()
    with torch.inference_mode(), np.load(src) as z:
        q, sha, raw = z["qpos"], z["sha256"], z["raw"]
        starts = {t: target(z, t) for t, _, g in item["decisions"] if g is not None}
        state = a.initial()
        goal = None
        n = 0
        for t in ticks(item):
            if t in starts:
                goal = starts[t]
                state = a.initial()[:6] + state[6:]
            frame = (ROOT / f"{t:04}.rgb").read_bytes()
            assert hashlib.sha256(frame).hexdigest() == sha[t, 1]
            rgb = torch.frombuffer(bytearray(frame), dtype=torch.uint8).reshape(
                240, 320, 3
            )
            wrist = rgb.permute(2, 0, 1)[None].float() / 255
            angles = torch.tensor(q[t, :6], dtype=torch.float32)[None]
            command, state = a(wrist, angles, goal, state)
            active = bool(state[3][0, a.base_width])
            if not np.array_equal(command[0].numpy(), raw[t]) or active:
                print(
                    "difference",
                    t,
                    "active",
                    active,
                    "old",
                    raw[t],
                    "new",
                    command[0].numpy(),
                    "passed False",
                    flush=True,
                )
                return
            n += 1
            if t == START + 54:
                print(
                    "counterexample",
                    t,
                    "active",
                    active,
                    "original and current",
                    raw[t],
                    flush=True,
                )
        print("identical commands and hashes", n, "passed", n == 575, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    (check if p.parse_args().check else frames)()
