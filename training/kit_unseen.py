"""Paired first-action test. Only the unrelated artwork changes between observations."""

import argparse
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from brain_act.neural import EVENTS, text_input
from evaluate import checksum, write
from library_scene import COMMANDS, LibrarySim, inventory
from pixel_layout import layout
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare

SEED = 49532106
ART = 40137


def patterns(seed, face, side):
    """Piecewise periodic random field over an entire 2x2 print, evaluated in RGB."""
    rng = np.random.default_rng([seed, face])
    axis = np.arange(2 * side, dtype=np.float32) / (2 * side)
    x, y = axis[None], axis[:, None]
    a, b, c, d = rng.uniform(-4, 4, size=4).astype(np.float32)
    wave = np.sin(2 * np.pi * (a * x + b * y)) + np.cos(2 * np.pi * (c * x + d * y))
    r, s = rng.uniform(0.25, 0.75, size=2).astype(np.float32)
    radius = np.hypot(x - r, y - s)
    fields = np.digitize(wave + 0.4 * np.sin(40 * radius), [-1.25, -0.5, 0, 0.8, 1.4])
    palette = rng.integers(30, 240, size=(6, 3), dtype=np.uint8)
    palette[0], palette[2], palette[5] = [244, 241, 220], [45, 37, 45], [237, 224, 214]
    tiles = palette[fields].reshape(2, side, 2, side, 3).transpose(0, 2, 1, 3, 4)
    return tiles.reshape(4, side, side, 3)[:, ::-1]


def spots(seed, face, side):
    """Second family of prints. No periodic fields or K27 palette."""
    rng = np.random.default_rng([seed, face])
    axis = np.arange(2 * side, dtype=np.float32) / (2 * side)
    x, y = axis[None], axis[:, None]
    rgb = np.empty((2 * side, 2 * side, 3), dtype=np.uint8)
    rgb[:] = rng.integers(158, 250, size=3)
    for radius in np.geomspace(0.35, 0.035, 30).astype(np.float32):
        cx, cy = rng.random(2, dtype=np.float32)
        mask = (x - cx) ** 2 + (y - cy) ** 2 < radius**2
        rgb[mask] = rng.integers(12, 249, size=3)
    tiles = rgb.reshape(2, side, 2, side, 3).transpose(0, 2, 1, 3, 4)
    return tiles.reshape(4, side, side, 3)[:, ::-1]


def substitute(env, kit, seed=ART, generator=patterns):
    """Change all sides of one kit inside the isolated test simulator only."""
    m = env.model
    mat = env.artwork[4 * kit : 4 * kit + 4]
    tex = m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    if np.any(tex < 0) or np.unique(tex).size != 24:
        raise ValueError("Expected 24 separate face textures")
    side = int(m.tex_width[tex[0, 0]])
    if not (np.all(m.tex_width[tex] == side) and np.all(m.tex_height[tex] == side)):
        raise ValueError("Unequal face sizes")
    env._renderer.close()
    for face in range(6):
        group = generator(seed, face, side)
        for t, pixels in zip(tex[:, face], group, strict=True):
            c, p = int(m.tex_nchannel[t]), int(m.tex_adr[t])
            target = m.tex_data[p : p + side * side * c].reshape(side, side, c)
            target[:, :, :3] = pixels
    env._renderer = mujoco.Renderer(m, height=240, width=320)


def scene(env, rig, i, seed=SEED):
    kit = i % 2
    rng = np.random.default_rng([seed, i, 7432])
    ids = inventory(rng, kit, (i // 2) % 4)
    label = int(6 * kit + rng.integers(6))
    env.bind(ids)
    layout(env, seed, i, None)
    rig.vary(seed, i, shifted=True)
    truth = sorted(int(p % 4) for p in ids if p // 4 == kit)
    return frame(env, "top"), label, truth


def predict(net, top, label, truth):
    event, goal, memory, _ = net(text_input(COMMANDS[label]), top, net.initial())
    p = memory[5][0, 6:]
    found = torch.where(p[:4] > 0.5)[0].tolist()
    count = int(p[4:].argmax())
    stopped = EVENTS[int(event)] == "stop"
    target = [int(x.argmax()) for x in goal[0, :22].split([4, 6, 4, 8])]
    part = target[0]
    choice = (
        stopped
        if not truth
        else (
            not stopped
            and int(goal[0, 24:].argmax()) == label // 6
            and part in truth
            and target == [part, label % 6, 0, part]
        )
    )
    return {
        "rgb_sha256": hashlib.sha256(top.numpy().tobytes()).hexdigest(),
        "predicted": found,
        "number": count,
        "request": None if stopped else target,
        "choice": choice,
        "extra": bool(set(found) - set(truth)),
        "missing": bool(set(truth) - set(found)),
        "false_full": count == 4,
        "success": choice and found == truth and count == len(truth),
    }


def summarize(rows, kind):
    metrics = ["success", "choice", "extra", "missing", "false_full"]
    totals = {key: sum(row[kind][key] for row in rows) for key in metrics}
    totals["by_count"] = [
        sum(r[kind]["success"] for r in rows if len(r["truth"]) == n) for n in range(4)
    ]
    totals["gate"] = totals["success"] >= 144 and totals["extra"] <= 8
    return totals


@torch.inference_mode()
def measure(tag, path, holdout=False):
    prepare()
    seed, art, generator = (
        (8135792, 697054, spots) if holdout else (SEED, ART, patterns)
    )
    weights = OUT / (tag + ".pt")
    brain = load(weights).brain
    rows = []
    for kit in range(2):
        env = LibrarySim()
        rig = RandomMount(env)
        try:
            poses = {}
            control = {}
            for kind in ("known", "novel"):
                for i in range(kit, 160, 2):
                    if kind == "novel" and i % 40 == kit:
                        substitute(
                            env, 1 - kit, seed=art + i // 40, generator=generator
                        )
                    top, label, truth = scene(env, rig, i, seed)
                    obs = predict(brain, top, label, truth)
                    if kind == "known":
                        poses[i] = env.data.qpos.copy()
                        control[i] = (obs, label, truth)
                    else:
                        np.testing.assert_array_equal(env.data.qpos, poses[i])
                        old, name, answer = control[i]
                        if (name, answer) != (label, truth):
                            raise ValueError("Unpaired conditions")
                        rows.append(
                            {
                                "index": i,
                                "label": label,
                                "truth": truth,
                                "known": old,
                                "novel": obs,
                            }
                        )
        finally:
            env.close()
    rows.sort(key=lambda r: r["index"])
    summary = {k: summarize(rows, k) for k in ("known", "novel")}
    summary["changed"] = sum(
        row["known"]["rgb_sha256"] != row["novel"]["rgb_sha256"] for row in rows
    )
    print(tag, "paired", len(rows), summary, flush=True)
    write(
        path,
        {
            "model": checksum(weights),
            "seed": seed,
            "art": art,
            "generator": generator.__name__,
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("output", type=Path)
    parser.add_argument("--holdout", action="store_true")
    opt = parser.parse_args()
    measure(opt.tag, opt.output, opt.holdout)
