"""Wrist recognition dev set with correlated print colours and partly built squares."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from pixel_layout import sample, set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from transfer_layout import disjoint

DEV = (1530392, 832179, 8, "u80")
SIZE = 48


def cloth(seed, face, side):
    from training.trio_sources import art

    rng = np.random.default_rng([seed, face, 2713])
    alpha = rng.uniform(0.35, 0.85)
    base = art(seed, face, side)
    return (base * alpha + (1 - alpha) * base[:1]).astype(np.uint8)


def reference(seed, painter=cloth):
    import torch

    pics = np.stack([painter(seed, f, 128)[:, ::-1] for f in range(6)], axis=1)
    small = [
        np.asarray(Image.fromarray(x).resize((16, 16)))
        for x in pics.reshape(-1, 128, 128, 3)
    ]
    return torch.tensor(np.stack(small)).permute(0, 3, 1, 2).float() / 127.5 - 1


def layout(seed, i):
    rng = np.random.default_rng([seed, i, 917])
    n = i % 4
    ids = rng.permutation(4)
    center = rng.uniform([0.188, -0.086], [0.220, 0.086])
    goal = int(rng.integers(6))
    for j in range(5000):
        pos, face, yaw = sample(seed, i + j * 10000)
        if i % 8 >= 4:
            order = np.argsort(pos[:, 0])
            if pos[order[0], 0] > 0.067:
                continue
            idx = np.r_[rng.permutation(order[1:]), order[0]]
            pos, face, yaw = pos[idx], face[idx], yaw[idx]
            pos[-1] += rng.uniform(-0.009, 0.009, 2)
        if n:
            corners = np.asarray(CELL_CENTERS)[ids[:n]]
            pos[:n] = center + corners + np.sign(corners) * 0.00055
            yaw[:n] = rng.normal(0, 0.009, n)
            face[:n] = goal
        if disjoint(pos, yaw):
            return np.column_stack(
                [pos, face, yaw, ids + 8, np.arange(4) < n, np.tile(center, (4, 1))]
            )
    raise RuntimeError(i)


def render(config=DEV, painter=cloth, *, train=None):
    from training.kit_unseen import substitute
    from training.trio_sources import TrainingSim

    seed, base, count, label = config
    dest = Path("outputs/unseen") / label
    dest.mkdir(exist_ok=True, parents=True)
    env = TrainingSim()
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    try:
        rig = RandomMount(env)
        for group in range(count):
            substitute(env, 0, base + group, painter)
            for start in range(SIZE * group, SIZE * (group + 1), 16):
                path = dest / f"views-{start:04d}.npy"
                if path.exists():
                    continue
                batch = []
                for i in range(start, start + 16):
                    target = layout(seed, i)
                    env.bind(target[:, 4].astype(int) % 4)
                    env.reset("scatter_0")
                    rig.vary(
                        seed,
                        i,
                        shifted=True,
                        train=config != DEV if train is None else train,
                    )
                    set_cubes(
                        env, target[:, :2], target[:, 2].astype(int), target[:, 3]
                    )
                    for name in CUBES:
                        env.data.joint(name + "_free").qpos[2] = 0.01994
                    views = []
                    for q in poses:
                        env.data.qpos[:6] = q
                        mujoco.mj_forward(env.model, env.data)
                        views.append(env.frames(["wrist"])["wrist"].copy())
                    batch.append(views)
                np.save(path.with_suffix(".tmp.npy"), batch)
                path.with_suffix(".tmp.npy").rename(path)
            print(SIZE * (group + 1), "wrist samples", flush=True)
    finally:
        env.close()


def batches(act, config=DEV, painter=cloth):
    import torch
    from torch.nn import functional as F

    from training.trio_projection import encode, rows
    from training.unseen_grip_data import MODELS
    from training.unseen_texture import read

    seed, base, count, label = config
    mat = read(MODELS / "u58-package.pt")["projections"][1]
    dest = Path("outputs/unseen") / label
    for group in range(count):
        raw = rows(reference(base + group, painter))
        act.attention.appearance.keys[48:].copy_(encode(F.linear(raw, mat)))
        for start in range(SIZE * group, SIZE * (group + 1), 16):
            path = dest / f"views-{start:04d}.npy"
            frames = torch.from_numpy(np.load(path, mmap_mode="c"))
            labels = torch.tensor(
                np.stack([layout(seed, i) for i in range(start, start + 16)]),
                dtype=torch.float32,
            )
            for j in range(0, len(frames), 2):
                yield frames[j : j + 2], labels[j : j + 2]


def test():
    import torch

    from library_scene import ROOT
    from reference_policy import build
    from reference_setup import MANIFEST
    from training.kit_data import prepare
    from training.neural_priority import SITES
    from training.unseen_grip_data import DATA, MODELS
    from training.unseen_neighbor_check import predict
    from training.unseen_texture import read
    from unseen_setup import install

    prepare()
    net = build(install(read(MODELS / "u58-package.pt"), ROOT / "dogs.zip", MANIFEST))
    act = net.act
    scores, labels, selected = [], [], []
    with torch.inference_mode():
        for frames, y in batches(act):
            d = predict(act, frames, y)
            a, b, c = frames.float().permute(0, 1, 4, 2, 3).unbind(1)
            grid, color, _ = act.adapt.grid(
                a / 255, act.adapt.initial().expand(len(a), -1)
            )
            pair = torch.stack(
                [act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1
            )
            att, ix, h, _, _ = act.attention(pair)
            key = att.gather(
                1, y[:, :, 4].long()[..., None].expand(-1, -1, att.shape[-1])
            )
            peak = key @ (SITES[ix] + h[:, :, 1:3] * 0.008)
            distance = torch.cdist(peak, y[..., :2])
            selected.append((distance < 0.012).float() @ y[:, :, 5:])
            scores.append(d)
            labels.append(y)
            if len(scores) % 24 == 0:
                print(len(scores) * 2, "evaluated", flush=True)
    d, truth, chosen = map(torch.cat, (scores, labels, selected))
    np.savez(
        DATA / "u80.npz", scores=d.numpy(), labels=truth.numpy(), chosen=chosen.numpy()
    )
    report()


def report():
    with np.load("data/unseen/u80.npz") as results:
        d, truth, chosen = (results[k] for k in ("scores", "labels", "chosen"))
    free = truth[:, :, 5] == 0
    edge = (np.arange(len(truth)) % 8 >= 4)[:, None] & (np.arange(4) == 3)
    hit = (chosen[..., 0] > 0) & free
    gross = d[..., 1] > 10
    for mask in (free, edge):
        print(
            "n",
            int(mask.sum()),
            "miss",
            int((((d[..., 1] >= 3) | (d[..., 2] >= 10)) & mask).sum()),
            "gross",
            int((gross & mask).sum()),
            "assembled",
            int((hit & mask).sum()),
        )
    assert int(free.sum()) == 960 and int(edge.sum()) == 192
    print("actionable", int((free & gross).sum()) > 19 or int(hit.sum()) > 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("render", "check", "report"))
    {"render": render, "check": test, "report": report}[p.parse_args().job]()
