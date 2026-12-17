"""Sim-only tests. No camera or pose metadata crosses the Observation boundary."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.free_vision import detect
from brain_act.router import Observation
from free_layout import positions
from sim import CUBES, Sim
from task import COMMANDS, GOALS, prepare_cube, top_face
from training.rollin import diagnostics, step
from transfer_layout import configure, layout

DEV = 918031
GROUPS = (
    "control",
    "light",
    "mount",
    "joints",
    "close",
    "board",
    "mixed",
    "blocked",
    "tabletop",
)


def arrange(s, seed, index, group, fruit):
    """Use a frame attached to the robot. Vary camera extrinsics and remove tape."""
    if group not in GROUPS:
        raise ValueError(group)
    if group == "tabletop":
        return layout(s, seed, index, fruit)
    s.reset("scatter_0", goal=GOALS[fruit])
    configure(s, seed, index, group)
    m = s.model
    rng = np.random.default_rng([seed, index, 74])
    pts = positions(rng)
    if group == "board":
        # Place an arbitrary piece where the model expects to assemble.
        pts[1] = [0.24, 0]
    if group == "blocked":
        for candidate in rng.uniform([0.183, -0.052], [0.277, 0.052], (128, 2)):
            if np.linalg.norm(pts[[0, 2, 3]] - candidate, axis=1).min() >= 0.060:
                pts[1] = candidate
                break
        else:
            raise RuntimeError("No unobstructed placement inside board")
    if group == "close":
        # Place a pair at 57-61 mm. Circumradii sum to 56.57 mm.
        for theta in rng.uniform(-np.pi, np.pi, 128):
            p = pts[0] + rng.uniform(0.057, 0.061) * np.array(
                [np.cos(theta), np.sin(theta)]
            )
            if (
                0.099 < p[0] < 0.293
                and abs(p[1]) < 0.126
                and np.linalg.norm(pts[2:] - p, axis=1).min() > 0.061
                and 0.10 < np.linalg.norm(p - [0.038835, 0]) < 0.278
            ):
                pts[1] = p
                break
        else:
            raise RuntimeError("No close pair")
    for name, p in zip(CUBES, pts, strict=True):
        j = s.data.joint(name + "_free")
        j.qpos[:2] = p
        j.qpos[3:] = [1, 0, 0, 0]
        j.qvel[:] = 0
    mujoco.mj_forward(m, s.data)
    rng = np.random.default_rng([seed, index, 75])
    for name in CUBES:
        f = int(rng.integers(6))
        if not prepare_cube(s, s.data.body(name), f, rng.uniform(-np.pi, np.pi)):
            raise ValueError(f"obstructed setup {group} {index}")


def observe(s, fruit):
    frame = s.frames()
    return Observation(
        COMMANDS[fruit], frame["top"], frame["wrist"], s.data.qpos[s._joint_qpos].copy()
    )


@torch.inference_mode()
def probe(s, actor, fruit):
    actor.reset()
    original = np.stack([s.data.body(n).xpos.copy() for n in CUBES])
    faces = [top_face(s.data.body(n)) for n in CUBES]
    row = {
        "correct": 0,
        "held": False,
        "clean": False,
        "decision": "timeout",
        "jump": 0.0,
    }
    for _ in range(10):
        obs = observe(s, fruit)
        chunk = actor(obs)
        decision = actor.decision[0]
        if decision == "continue" or decision == "repeat":
            step(s, chunk)
            continue
        if decision == "align":
            row["jump"] = max(
                row["jump"], float(np.abs(chunk[0, :5] - obs.joints[:5]).max())
            )
            step(s, chunk)
            continue
        row["decision"] = decision
        img = actor.top_view if hasattr(actor, "top_view") else obs.top
        poses, objects = detect(actor.segment, actor.eyes, img)
        found = set()
        for (p, _), label in zip(poses, objects.tolist(), strict=True):
            c = label // 24
            xy = (p - actor.reach.camera.numpy()) / actor.eyes.scale.numpy()
            if (
                np.linalg.norm(xy - original[c, :2]) <= 0.001
                and label % 24 // 4 == faces[c]
            ):
                found.add(c)
        row["correct"] = len(found)
        if decision != "pick":
            return row
        row["jump"] = max(
            row["jump"], float(np.abs(chunk[0, :5] - obs.joints[:5]).max())
        )
        step(s, chunk)
        while actor.pending:
            chunk = actor(observe(s, fruit))
            if actor.decision[0] != "continue":
                row["decision"] = actor.decision[0]
                return row
            step(s, chunk)
        row["held"] = bool(diagnostics(s, 0)[3])
        row["drift"] = round(
            float(
                max(
                    np.linalg.norm(s.data.body(n).xpos - original[c])
                    for c, n in enumerate(CUBES)
                    if c != 0
                )
                * 1000
            ),
            3,
        )
        row["clean"] = row["held"] and row["drift"] <= 2
        return row
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="VLA3R")
    parser.add_argument("--groups", nargs="+", default=GROUPS[:7], choices=GROUPS)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.model == "VLA3R":
        from brain_act.free_vla import load
    else:
        from brain_act.transfer import load
    actor = load(f"checkpoints/{args.model}.pt")
    s = Sim(light_render=not args.full)
    output = {}
    try:
        for group in args.groups:
            rows = output[group] = []
            for i in range(args.count):
                fruit = list(COMMANDS)[i % 6]
                arrange(s, DEV, i, group, fruit)
                rows.append(probe(s, actor, fruit))
            print(
                group,
                "located",
                sum(t["correct"] for t in rows),
                "held",
                sum(t["held"] for t in rows),
                "clean",
                sum(t["clean"] for t in rows),
                "joint jump max",
                round(max(t["jump"] for t in rows), 3),
                Counter(t["decision"] for t in rows),
                flush=True,
            )
            args.out.write_text(json.dumps(output, indent=2) + "\n")
    finally:
        s.close()


if __name__ == "__main__":
    main()
