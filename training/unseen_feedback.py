"""Experimental release perception. Train on regrips, split by held pose, not view."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_cohorts import grouped, initial
from training.unseen_grip_data import DATA, MODELS

ARCHIVE = Path("data/library")
DEST = MODELS / "u32.pt"


class Displacement(nn.Module):
    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Conv2d(1, 12, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(12, 14, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(14, 20, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(600, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, flat):
        return self.read(4 * flat.view(-1, 1, 24, 20))


def samples(dev):
    meta = np.load("data/D048.npz" if dev else "data/D040.npz")["meta"]
    mask = torch.tensor((meta[:, 1:] != 9).any(axis=1)).repeat_interleave(24)
    known = []
    for group in ("", "dogs-"):
        path = ARCHIVE / f"{group}held-{int(dev)}.pt"
        _, x, y = torch.load(path, weights_only=True, mmap=True)
        assert len(y) == len(mask)
        known.append((x[mask], y[mask, 1]))
    other = []
    for rgb, truth, last, _ in grouped("dev" if dev else "train"):
        gray = F.avg_pool2d(rgb[:, :, :96, 8:88].mean(1, True), 4)
        other.append(((gray - 0.4).flatten(1)[last != 9], truth[last != 9]))
    return [
        tuple(torch.cat(t) for t in zip(*group, strict=True))
        for group in (known, other)
    ]


@torch.no_grad()
def score(m, data):
    return torch.stack(
        [
            (torch.cat([m(z) for z in x.split(96)]).flatten() - y)
            .abs()
            .quantile(torch.tensor([0.5, 0.95, 0.99]))
            for x, y in data
        ]
    )


def pass_gate(before, after):
    return bool(
        (after[:, 1] <= 0.85 * before[:, 1]).all()
        and (after[:, 0] <= before[:, 0] + 0.025).all()
    )


def train(*, cached=False):
    prepare()
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.manual_seed(29790113)
    if cached:
        train_sets, dev = torch.load(
            DATA / "u32-features.pt", weights_only=True, mmap=True
        )
    else:
        dev = samples(True)
        train_sets = samples(False)
    print("counts", *([len(x) for x, _ in a] for a in (train_sets, dev)), flush=True)
    old = score(initial(), dev)
    print("old", old.tolist(), flush=True)
    net = Displacement()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = None
    last = 0
    for step in range(1, 1101):
        group = []
        for x, t in train_sets:
            j = torch.randint(len(t), (32,))
            group.append((x[j], t[j]))
        a, b = [torch.cat(z) for z in zip(*group, strict=True)]
        if step % 3:
            a = a * (0.95 + 0.1 * torch.rand(len(a), 1)) + 0.008 * torch.randn(
                len(a), 1
            )
        loss = F.smooth_l1_loss(net(a).flatten(), b, beta=0.35)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        if step in (400, 800):
            opt.param_groups[0]["lr"] *= 0.42
        if not step % 50:
            result = score(net, dev)
            passed = pass_gate(old, result)
            key = (
                not passed,
                float((result[:, 1] / old[:, 1]).amax()),
                float(result[:, 0].mean()),
            )
            print(step, result.numpy().round(4).tolist(), "passed", passed, flush=True)
            if best is None or key < best:
                best, last = key, step
                torch.save(net.state_dict(), DEST)
            if step - last >= 250 or (passed and key[1] < 0.67):
                break
    print("chosen", last, best, checksum(DEST), flush=True)


@torch.inference_mode()
def holdout():
    from reference_policy import load
    from training.unseen_release_views import DEST as VIEWS

    prepare()
    old = np.load(DATA / "depth-rgb.npy")[:, 0]
    net = Displacement().eval()
    net.load_state_dict(torch.load(DEST, weights_only=True))
    act = load(MODELS / "u14.pt").act
    inputs = []
    for start in range(0, len(old), 32):
        pairs = np.load(VIEWS / f"views-{start:03}.npy", mmap_mode="c")
        for pair in pairs:
            home, frame = torch.from_numpy(pair).permute(0, 3, 1, 2).float() / 255
            grid, color, _ = act.adapt.grid(home[None], act.adapt.initial())
            rgb = act.adapt.sample(frame[None], grid[:, ::2, ::2], color)
            gray = F.avg_pool2d(rgb[:, :, :96, 40:120].mean(1, True), 4)
            inputs.append((gray - 0.4).flatten(1))
    inputs = torch.cat(inputs)
    np.testing.assert_allclose(
        torch.cat([act.contact.shift(x[None]) for x in inputs]).flatten().numpy(),
        old[:, 7] + old[:, 8],
        atol=1e-5,
    )
    pairs = [(inputs, torch.tensor(old[:, 7]).float())]
    a, b = (score(m, pairs) for m in (act.contact.shift, net))
    print("U27", a, b, "passed", pass_gate(a, b), flush=True)
    np.save(DATA / "u32-depth.npy", net(inputs).numpy().flatten())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cached", action="store_true", help="Train from published features"
    )
    parser.add_argument(
        "--export", action="store_true", help="Write features from private scenes"
    )
    args = parser.parse_args()
    if args.export:
        prepare()
        path = DATA / "u32-features.pt"
        if path.exists():
            raise FileExistsError(path)
        torch.save((samples(False), samples(True)), path)
        print(path, checksum(path), flush=True)
    else:
        train(cached=args.cached)
        if not args.cached:
            holdout()
