"""Shared feature learning for the observed and intended appearance of a cell."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, prepare
from training.trio_cells import source_pairs
from training.trio_transfer import read


class SharedVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(3, 10, 3, 1, 1),
            nn.GroupNorm(5, 10),
            nn.SiLU(),
            nn.Conv2d(10, 8, 3, 1, 1),
        )
        self.classify = nn.Sequential(
            nn.Conv2d(21, 20, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(20, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 40, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(360, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        a, b = x[:, :3], x[:, 3:6]
        left, right = self.encode(torch.cat([a, b])).chunk(2)
        delta = (left - right).abs()
        shared = (left + right) * 0.5
        raw = a - b
        color = raw - raw.mean((-2, -1), True)
        contrast = (a.mean(1, True) - 0.5).abs() + (b.mean(1, True) - 0.5).abs()
        inputs = torch.cat(
            [delta, shared, 4 * color.abs(), contrast, raw.mean(1, True)], 1
        )
        return self.classify(inputs)

    def compare(self, pairs):
        return self(pairs.flatten(1, 2)).flatten()


def exposure(data, rng, training=False):
    x, y = data
    raw, ref = x.unbind(1)
    n = len(raw)
    scale = torch.rand(n, 1, 1, 1, generator=rng) * 0.30 + 0.85
    bias = (torch.rand(n, 3, 1, 1, generator=rng) - 0.5) * 0.08
    if training:
        contrast = torch.rand(n, 1, 1, 1, generator=rng) * 0.34 + 0.87
        blur = torch.rand(n, 1, 1, 1, generator=rng) * 0.52 - 0.16
        raw = torch.lerp(raw, F.avg_pool2d(raw, 3, 1, 1, count_include_pad=False), blur)
        raw = (raw - 0.5) * contrast + 0.5
    return torch.stack([(raw * scale + bias).clamp(0, 1), ref], 1), y


@torch.no_grad()
def metric(m, data, stress):
    x, y = data
    p = torch.cat([m.compare(batch) for batch in x.split(48)]) > 0
    true, false_shift, yaw, other = [
        float(p[t].float().mean()) for t in (y == 0, y == 1, y == 2, y >= 3)
    ]
    fail = max(0, (0.9 if stress else 0.94) - true) + 2 * max(0, other - 0.01)
    if not stress:
        fail += max(0, false_shift - 0.25)
    print([round(v, 4) for v in [true, false_shift, yaw, other]], end=" ", flush=True)
    return fail, -true + 0.36 * false_shift + 0.12 * yaw + 2 * other


def fit():
    torch.manual_seed(381952)
    gen = torch.Generator().manual_seed(594582)
    devgen = torch.Generator().manual_seed(4808535)
    train, dev = source_pairs()
    synthetic, held = [
        torch.load(ROOT / f"k47-{i}.pt", weights_only=True, mmap=True) for i in [0, 1]
    ]
    checks = [dev, held, exposure(dev, devgen), exposure(held, devgen)]
    m = SharedVerifier()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0019)
    best, last = (1e3, 1e3), 0
    for it in range(1, 1401):
        batch = []
        for x, y in (train, synthetic):
            ids = torch.randint(len(y), (36,))
            batch.append((x[ids], y[ids]))
        rgb, labels = (torch.cat(v) for v in zip(*batch, strict=True))
        if it % 3:
            rgb, _ = exposure((rgb, labels), gen, True)
        score = m.compare(rgb)
        loss = F.binary_cross_entropy_with_logits(score, (labels == 0).float())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it in (450, 900, 1200):
            opt.param_groups[0]["lr"] *= 0.5
        if it % 50 == 0:
            print("step", it, end=" ")
            results = [metric(m, c, i >= 2) for i, c in enumerate(checks)]
            now = tuple(sum(v) for v in zip(*results, strict=True))
            print("excess", round(now[0], 5), flush=True)
            if now < best:
                last, best = it, now
                torch.save(m.state_dict(), OUT / "k50.pt")
            if best[0] == 0 or it - last >= 300:
                break
    print(
        "best", last, best, "gate", best[0] == 0, checksum(OUT / "k50.pt"), flush=True
    )


def evaluate(digest):
    if digest != checksum(OUT / "k50.pt"):
        raise ValueError("Checker changed")
    m = SharedVerifier()
    m.load_state_dict(read("k50"))
    print("transfer gate", metric(m, source_pairs(True)[1], False)[0] == 0)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        fit()
