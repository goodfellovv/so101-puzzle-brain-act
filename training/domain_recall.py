"""Measure paired detection from fixed S19 development states on the full renderer."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.free_vision import detect
from brain_act.mount import balance, correct, features, rectify
from brain_act.transfer import load
from sim import Sim
from training.domain_probe import DEV
from transfer_layout import configure


def snapshots():
    folder = Path("runs/transfer-S19")
    lengths = {
        "align": 32,
        "clear": 305,
        "pick": 145,
        "turn": 288,
        "place": 150,
        "recover": 52,
    }
    for i, r in enumerate(json.loads((folder / "summary.json").read_text()), 12):
        t, ticks = 0, [32]
        for event in r["events"]:
            name = event[0]
            t += lengths.get(name, 0)
            if name in ("clear", "place") and t <= r["trial"]["steps"]:
                ticks.append(t)
        for t in ticks[: 3 if i == 13 else 4]:
            yield i, t
        if i == 17:
            yield i, ticks[-1]


def views(actor, cache):
    s = None
    try:
        for index, t in snapshots():
            path = cache / f"inspect{index:02}-{t:04}.npz"
            if path.exists():
                with np.load(path) as f:
                    yield index, t, f["rgb"], f["q"]
                continue
            if s is None:
                s = Sim()
            if t == 32:
                s.reset("scatter_0")
                configure(s, DEV, index)
                with np.load(f"runs/transfer-S19/{index:02d}.npz") as f:
                    qpos = f["qpos"]
            s.data.qpos[:] = qpos[t]
            mujoco.mj_forward(s.model, s.data)
            rgb = s.frames(["top"])["top"]
            if t == 32:
                gain = balance(rgb)
                shift = actor.entry.mount(
                    torch.as_tensor(features(correct(rgb, gain)), dtype=torch.float64)
                ).numpy()
            rgb = rectify(correct(rgb, gain), shift, actor.eyes.scale.numpy(), True)
            yield index, t, rgb, qpos[t]
    finally:
        if s is not None:
            s.close()


@torch.inference_mode()
def run(cache):
    actor = load("checkpoints/S19.pt")
    total = np.zeros((2, 3), int)
    for i, t, rgb, q in views(actor, cache):
        line = []
        target = q[6:].reshape(-1, 7)[:, :2]
        for mode in [False, True]:
            actor.segment.full_edges = mode
            poses, labels = detect(actor.segment, actor.eyes, rgb)
            hits = set()
            near = set()
            matched = []
            for (p, a), label in zip(poses, labels.tolist(), strict=True):
                xy = (p - actor.reach.camera.numpy()) / actor.eyes.scale.numpy()
                dist = np.linalg.norm(target - xy, axis=1) * 1e3
                k = int(dist.argmin())
                matched.append(k if dist[k] < 10 else -1)
                if label // 24 == k and dist[k] < 10:
                    hits.add(k)
                    if dist[k] <= 2:
                        near.add(k)
            false = len(matched) - len(set(matched) - {-1})
            total[int(mode)] += np.array([len(hits), len(near), false])
            line.append((sorted(hits), sorted(near), false))
        print(i, t, *line)
    print("identity/within 2mm/extra before and after", total.tolist())


def export():
    bundle = torch.load("checkpoints/S19.pt", mmap=True, weights_only=True)
    bundle["full_edges"] = True
    torch.save(bundle, "checkpoints/S20.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("outputs/transfer"))
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.export:
        export()
    else:
        run(args.cache)
