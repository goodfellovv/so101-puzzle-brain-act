"""Diagnostic wrist-only observations. No on-policy acceptance images or positions."""

import argparse

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from library_scene import ROOT, LibrarySim, inventory
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare
from training.kit_unseen import patterns, spots, substitute
from training.neural_priority import SITES

DATA = ROOT / "foreign-wrist.pt"


@torch.no_grad()
def generate(act, size, seed, art, train):
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    images = torch.empty(size, 3, 160, 160, dtype=torch.uint8)
    labels = torch.empty(size, 4, 5)
    for kit in (0, 1):
        s = LibrarySim()
        rig = RandomMount(s)
        try:
            for i in range(kit, size, 2):
                if i % 32 == kit:
                    family = patterns if train or (i // 32) % 2 == 0 else spots
                    substitute(s, 1 - kit, art + i // 32, family)
                rng = np.random.default_rng([seed, i, 236])
                ids = inventory(rng, kit, 1 + (i // 2) % 3)
                s.bind(ids)
                p, f, yaw = sample(seed, i)
                s.reset("scatter_0")
                set_cubes(s, p, f, yaw)
                for name in CUBES:
                    s.data.joint(name + "_free").qpos[2] = 0.01994
                rig.vary(seed, i, shifted=True, train=train)
                wrist = []
                for pose in poses:
                    s.data.qpos[:6] = pose
                    mujoco.mj_forward(s.model, s.data)
                    wrist.append(frame(s, "wrist"))
                grid, color, _ = act.adapt.grid(wrist[0], act.adapt.initial())
                pair = torch.stack(
                    [act.adapt.sample(v, grid, color) for v in wrist[1:]], 1
                )
                hand = act.attention.fuse(pair)
                images[i] = (hand[0] * 255).round().clamp(0, 255).byte()
                labels[i] = torch.as_tensor(
                    np.column_stack([p, f, yaw, np.where(ids // 4 == kit, ids, -1)])
                )
                if i % 128 == 126 + kit:
                    print("data", seed, kit, i // 2 + 1, flush=True)
        finally:
            s.close()
    return images, labels


@torch.no_grad()
def capture(view, images):
    outputs = [view.retrieve((z.float() / 255 - 0.55) * 3)[:4] for z in images.split(8)]
    return tuple(torch.cat(t) for t in zip(*outputs, strict=True))


def errors(attention, ix, h, y):
    # Measure inferred locations after inference, solely for offline scoring.
    response = torch.cat([SITES[ix] + h[:, :, 1:3] * 0.008, h[:, :, 3:]], -1)
    ids = y[:, :, 4].long()
    value = (attention @ response).gather(
        1, ids.clamp_min(0)[:, :, None].expand(-1, -1, 4)
    )
    d = (value[:, :, :2] - y[:, :, :2]).norm(dim=-1) * 1000
    a = (
        (torch.atan2(value[:, :, 3], value[:, :, 2]) - 4 * y[:, :, 3])
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    miss = (d >= 3) | (a >= 10)
    bad = [int((miss & (ids // 4 == k)).sum()) for k in (0, 1)]
    large = int(((d > 10) & (ids >= 0)).sum())
    return bad, large


def check():
    prepare()
    net = load(OUT / "k30.pt")
    _, _, images, labels = torch.load(DATA, weights_only=True)
    att, ix, h, _ = capture(net.act.attention, images)
    assert int((labels[:, :, 4] >= 0).sum()) == 384
    bad, large = errors(att, ix, h, labels)
    print("K30 wrist errors", bad, ">10", large, "of 384", flush=True)
    print("selection failure confirmed", sum(bad) > 10 or large > 3)


def collect():
    prepare()
    act = load(OUT / "k30.pt").act
    train = generate(act, 384, 12637914, 481902, True)
    dev = generate(act, 192, 50749230, 862409, False)
    torch.save((*train, *dev), DATA)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["collect", "check"])
    if cli.parse_args().command == "collect":
        collect()
    else:
        check()
