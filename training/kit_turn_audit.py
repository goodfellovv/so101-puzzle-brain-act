"""Read-only forensic check. Re-render wrist images only AFTER all scores are final."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from evaluate import checksum, write
from library_trial import KitTask
from sim import CUBES
from training.closed_mount import RandomMount
from training.float_route import incidence
from training.kit_data import OUT, prepare
from training.train_brain import ALL
from trio_scene import TrioSim


def probes(q, options):
    # A mode change is recorded explicitly. Repeated decisions producing the
    # same mode cannot be located exactly. Inspect the stillest nearby grip.
    a, b = options[:-1], options[1:]
    changes = np.flatnonzero((a >= 1) & (a <= 4) & (b >= 2) & (b <= 7) & (a != b)) + 1
    points = {int(i): "change" for i in changes}
    held = (
        (options >= 2)
        & (options <= 4)
        & (q[:, 1] < -0.18)
        & (q[:, 2] > 0.21)
        & (q[:, 2] < 0.39)
        & (np.abs(q[:, 3] - 1.55) < 0.025)
        & (q[:, 5] < 0.42)
    )
    idx = np.flatnonzero(held)
    speed = np.linalg.norm(np.diff(q[:, :6], axis=0), axis=1)
    for group in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if len(group) < 4 or np.any(
            (changes >= group[0] - 25) & (changes <= group[-1] + 25)
        ):
            continue
        tick = group[speed[group[:-1]].argmin()]
        points[int(tick)] = "sample"
    return sorted(points.items())


def episode(sim, rig, act, row, log, *, memory=None, observer=None):
    command = KitTask(row["label"], [entry["identity"] for entry in row["cards"]])
    sim.bind(command.ids)
    spec, shift = rig.vary(row["seed"], row["index"], shifted=True)
    delta = shift.tolist()
    assert (
        command.command == row["command"]
        and spec == row["conditions"]
        and delta == row["displacement"]
    )
    n = row["steps"]
    if not n:
        return []
    q, goal, options, hashes = (
        log["qpos"][:n],
        log["goal"],
        log["latent"][:, 0].astype(int),
        log["sha256"],
    )

    def view(tick):
        sim.data.qpos[:] = q[tick]
        mujoco.mj_forward(sim.model, sim.data)
        frame = sim.frames(["wrist"])["wrist"]
        if hashlib.sha256(frame).hexdigest() != hashes[tick, 1]:
            raise ValueError(f"Wrist mismatch at {tick}")
        return torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255

    grid, white, _ = act.adapt.grid(view(0), act.adapt.initial())
    data = []
    starts = np.array([t for t, _, _ in row["decisions"]])
    moves = incidence()[0]
    for t, kind in probes(q, options):
        rgb = act.adapt.sample(view(t), grid[:, ::2, ::2], white)
        tip = sim.data.site("gripperframe")
        bases = [sim.data.body(name) for name in CUBES]
        d = np.array([np.linalg.norm(tip.xpos - b.xpos) for b in bases])
        nearest = int(d.argmin())
        hand = tip.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
        rotation = hand.T @ bases[nearest].xmat.reshape(3, 3)
        score = np.einsum("ijk,jk->i", np.asarray(ALL), rotation)
        true = int(score.argmax())
        tilt = float(np.rad2deg(np.arccos(np.clip((score[true] - 1) / 2, -1, 1))))
        piece, face = map(int, goal[t, :2])
        if memory is not None:
            act.contact.read.bank = memory[command.kit, piece][None]
        recognized = int(act.contact.vision(rgb)[0].argmax(1))
        held = int(command.ids[nearest])
        valid = held == 4 * command.kit + piece and d[nearest] < 0.025 and tilt < 20
        old = torch.eye(10)[options[t - 1]][None]
        candidate = act.choose(
            old,
            torch.tensor(q[t, :6], dtype=torch.float32)[None],
            rgb,
            torch.eye(6)[face][None],
            torch.eye(4)[piece][None],
        )[0]
        attempt = int(starts[starts <= t].max())
        prev = data[-1] if data else None
        expected = None
        if (
            prev
            and prev["attempt"] == attempt
            and prev["valid"]
            and prev["mode"] in (2, 3, 4)
        ):
            expected = int(moves[prev["pose"], prev["mode"] - 2])
        data.append(
            {
                "tick": t,
                "probe": kind,
                "attempt": attempt,
                "part": piece,
                "held": held,
                "distance_mm": round(float(d[nearest] * 1000), 2),
                "residual_deg": round(tilt, 2),
                "valid": bool(valid),
                "pose": true,
                "read": recognized,
                "mode": int(options[t]),
                "candidate": int(candidate.argmax(1)),
                "expected": expected,
            }
        )
        if observer is not None:
            depth = 1000 * (bases[nearest].xpos - tip.xpos) @ hand[:, 1]
            observer(data[-1], rgb, float(depth), act)
    return data


@torch.inference_mode()
def run(folder, dest):
    prepare()
    summary = json.loads((folder / "results.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    weights = OUT / "k39.pt"
    assert summary["complete"] and len(summary["trials"]) == 10
    assert checksum(weights) == plan["frozen"][str(weights)]
    assert plan["distribution"] == "library-dogs-v1"
    model = load(weights)
    sim = TrioSim()
    rig = RandomMount(sim)
    cases = []
    try:
        for i, row in enumerate(summary["trials"]):
            file = folder / f"{i:02}.npz"
            assert checksum(file) == row["trace_sha256"]
            with np.load(file) as log:
                points = episode(sim, rig, model.act, row, log)
            valid = [p for p in points if p["valid"]]
            miss = [p for p in valid if p["pose"] != p["read"]]
            wrong = [
                p
                for p in valid
                if p["expected"] is not None and p["pose"] != p["expected"]
            ]
            counts = {
                "index": i,
                "passed": row["success"],
                "checked": len(points),
                "valid": len(valid),
                "wrong_vision": len(miss),
                "wrong_exact": sum(p["probe"] == "change" for p in miss),
                "transition_disagreements": len(wrong),
            }
            print(counts, flush=True)
            cases.append(dict(counts, probes=points))
    finally:
        sim.close()
    write(dest, {"diagnostic_only": True, "seed": plan["seed"], "cases": cases})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    run(args.folder, args.dest)
