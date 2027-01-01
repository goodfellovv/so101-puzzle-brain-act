"""Supervise ACT when the goal disappears between the top scan and wrist observation."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.comparison import Comparison
from evaluate import checksum
from library_scene import inventory
from pixel_layout import sample, set_cubes
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_projection import encode, rows
from training.trio_sources import TrainingSim, art
from training.unseen_coherence import reference
from training.unseen_disengagement import net_state
from training.unseen_grip_data import DATA, MODELS
from training.unseen_similar import twins
from training.unseen_texture import read

TRAIN = (53022107, 179351, 16, "u133-fit")
DEV = (42710085, 951702, 8, "u133-dev")
SIZE = 48


def painter(seed, face, side):
    return (art if (seed // 2) % 2 else twins)(seed, face, side)


def labels(seed, i):
    rng = np.random.default_rng([seed, i, 517])
    gone = bool(i % 2)
    n = (i // 2) % (4 if gone else 5)
    body = inventory(rng, 0, n + int(gone))
    missing = int(rng.choice(np.flatnonzero(body < 4))) if gone else None
    y = np.isin(np.arange(4), np.delete(body, missing) if gone else body)
    assert y.sum() == n and len(np.unique(body)) == 4
    return body, missing, y


def render(config):
    prepare()
    seed, first, count, label = config
    dest = Path("outputs/unseen") / label
    dest.mkdir(exist_ok=True, parents=True)
    env = TrainingSim()
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    try:
        rig = RandomMount(env)
        for g in range(count):
            substitute(env, 0, first + g, painter)
            substitute(env, 1, first + g + 50, art)
            for start in range(SIZE * g, SIZE * (g + 1), 16):
                path = dest / f"views-{start:04d}.npy"
                if path.exists():
                    continue
                batch = []
                for i in range(start, start + 16):
                    ids, removed, _ = labels(seed, i)
                    env.bind(ids)
                    env.reset("scatter_0")
                    rig.vary(seed, i, shifted=True, train=config == TRAIN)
                    set_cubes(env, *sample(seed, i))
                    for name in CUBES:
                        env.data.joint(name + "_free").qpos[2] = 0.01994
                    views = []
                    for j, q in enumerate(poses):
                        if j == 1 and removed is not None:
                            env.data.joint(CUBES[removed] + "_free").qpos[2] = -0.730
                        env.data.qpos[:6] = q
                        mujoco.mj_forward(env.model, env.data)
                        views.append(env.frames(["wrist"])["wrist"].copy())
                    batch.append(views)
                np.save(path.with_suffix(".tmp.npy"), batch)
                path.with_suffix(".tmp.npy").rename(path)
            print(label, SIZE * (g + 1), "wrist samples", flush=True)
    finally:
        env.close()


def vision(act, views, check=False):
    a, b, c = views.float().permute(0, 1, 4, 2, 3).unbind(1)
    grid, color, _ = act.adapt.grid(a / 255, act.adapt.initial().expand(len(a), -1))
    pair = torch.stack([act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1)
    v = act.attention
    seen = []
    hook = v.vote.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    try:
        v(pair)
    finally:
        hook.remove()
    x = seen[0].reshape(len(a), 3, 4, 4, 26)[:, 2].clone()
    if check:
        frame = (v.fuse(pair) - 0.55) * 3
        att, ix, h, coarse, _ = v.encoder.retrieve(frame)
        tokens = v.positions[ix] + 4 * h[:, :, 1:3]
        from brain_act.detail import DetailView

        fine = DetailView.refine(v, frame, tokens)
        sel = att[:, -4:]
        expected = Comparison.signals(
            coarse[:, :4, -4:],
            fine[:, :, -4:],
            h[:, :4],
            sel[:, :, :4],
            sel.amax(-1),
            torch.cdist(sel @ tokens, tokens[:, :4]),
        )
        torch.testing.assert_close(x, expected, rtol=0, atol=0)
    return x


def balance(data):
    x, y, gone = data
    assert x.isfinite().all() and x.shape == (len(y), 4, 4, 26)
    for mask in (~gone, gone):
        a, b = int(y[mask].sum()), int((~y[mask]).sum())
        assert a >= 100 and b >= 100
        print("size", 4 - int(gone[mask][0]), "positive", a, "negative", b, flush=True)


@torch.inference_mode()
def extract(config):
    prepare()
    seed, first, count, label = config
    dest = Path("outputs/unseen") / label
    output = DATA / f"{label}.pt"
    if output.exists():
        balance(read(output))
        return
    act = build(net_state(first, "u126-package")).act
    proj = read(MODELS / "u126-package.pt")["projections"][1]
    measured = []
    for g in range(count):
        saved = dest / f"signals-{g:02d}.pt"
        if not saved.exists():
            raw = rows(reference(first + g, painter))
            act.attention.appearance.keys[48:].copy_(encode(F.linear(raw, proj)))
            records = []
            for start in range(SIZE * g, SIZE * (g + 1), 16):
                frames = torch.from_numpy(
                    np.load(dest / f"views-{start:04d}.npy", mmap_mode="c")
                )
                for j, views in enumerate(frames.split(2)):
                    x = vision(act, views, check=not records)
                    items = [
                        labels(seed, i)
                        for i in range(start + 2 * j, start + 2 * j + len(views))
                    ]
                    y = torch.tensor(np.stack([v[2] for v in items]))
                    missing = torch.tensor([v[1] is not None for v in items])
                    records.append((x, y, missing))
            torch.save(
                tuple(torch.cat(v) for v in zip(*records, strict=True)),
                saved.with_suffix(".tmp.pt"),
            )
            saved.with_suffix(".tmp.pt").rename(saved)
        measured.append(read(saved))
        print(label, g, "checked", flush=True)
    data = tuple(torch.cat(v) for v in zip(*measured, strict=True))
    balance(data)
    torch.save(data, output.with_suffix(".tmp.pt"))
    output.with_suffix(".tmp.pt").rename(output)
    print(label, checksum(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["render", "extract"])
    run = render if p.parse_args().task == "render" else extract
    for part in (TRAIN, DEV):
        run(part)
