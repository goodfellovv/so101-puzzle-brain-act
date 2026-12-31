"""Estimate grasp alignment from the addressed art and observed wrist features."""

from argparse import ArgumentParser

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.catalogue import PictureAttention
from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, dataset, prepare
from training.trio_focus import Focus, crop, proposals, view
from training.trio_projection import encode, rows
from training.trio_reference import prints
from training.trio_sources import printed
from training.trio_transfer import read
from training.trio_wrist_data import config, data


class Match(nn.Module):
    def __init__(self):
        super().__init__()
        self.combine = nn.Sequential(
            nn.Linear(93, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 4)
        )

    @staticmethod
    def signals(rgb, previous, keys, windows):
        # Shared receptive fields with shifts at the feature resolution.
        axis = torch.linspace(-1.25, 1.25, 3)
        shift = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).reshape(
            1, 1, 9, 1, 2
        )
        grid = (windows[:, :, None] + shift).reshape(1, 180, 81, 2) / 16
        patches = F.grid_sample(
            rgb, grid.expand(len(rgb), -1, -1, -1), align_corners=False
        )
        q = PictureAttention.encode(patches.transpose(1, 2).flatten(2))
        matches = q @ F.normalize(keys, dim=-1).transpose(-1, -2)
        score = (
            matches.unflatten(1, (4, 5, 9))
            .permute(0, 1, 4, 2, 3)
            .reshape(len(q), 24, 45)
        )
        weights = (48 * score.amax(-1)).softmax(-1)
        focus = (weights[:, None] @ score).squeeze(1)
        peak = focus.amax(-1, True)
        relative = (18 * (focus - peak)).clamp_min(-8)
        return torch.cat(
            [previous, peak, relative, 10 * (relative * 2.7).softmax(-1)], 1
        )

    def forward(self, evidence):
        return F.pad(evidence[:, :2], (2, 0)) + self.combine(evidence)


def rendered(test):
    _, _, block, seed, material = config(test)
    x, y = data(test)
    for i in range(len(x)):
        y[i, :, 4] = torch.tensor(
            np.random.default_rng([seed, i, 640]).permutation(4) + 8
        )
    for i in range(0, len(x), block):
        yield x[i : i + block], y[i : i + block], printed(material + i // block)


def bundle(rows):
    return tuple(torch.cat(v) for v in zip(*rows, strict=True))


@torch.no_grad()
def extract(module, focus, base, sources):
    store = []
    for img, t, extra in sources:
        refs = base
        if extra is not None:
            refs = torch.cat([base, encode(F.linear(rows(extra), read("k45")[1]))])
        module.appearance.keys = nn.Parameter(refs)
        initial = proposals(module, img, t)
        for i in range(0, len(img), 4):
            pack = slice(i, i + 4)
            first = initial[pack].flatten(0, 1)
            input = img[pack].repeat_interleave(4, 0)
            zero = torch.zeros(len(first))
            rgb, _ = crop(input, first[:, :2], zero)
            adjust = focus(rgb, first[:, 2:])
            where = first[:, :2] + adjust[:, :2] * 0.004
            current, _ = crop(input, where, zero)
            labels = t[pack].flatten(0, 1)
            ids = labels[:, 4].long()
            selected = refs.unflatten(0, (-1, 6))[ids]
            features = Match.signals(
                current, adjust[:, 2:], selected, module.appearance.windows
            )
            angle = labels[:, 3] * 4
            truth = torch.cat(
                [
                    (labels[:, :2] - where) / 0.004,
                    torch.stack([angle.cos(), angle.sin()], 1),
                ],
                1,
            )
            store.append((features, truth, ids // 4))
    return bundle(store)


@torch.no_grad()
def quality(m, signals):
    x, y, group = signals
    pred = m(x) if m is not None else F.pad(x[:, :2], (2, 0))
    d = (y[:, :2] - pred[:, :2]).norm(dim=1) * 4
    a = (
        (F.normalize(pred[:, 2:], dim=-1) * y[:, 2:]).sum(-1).clamp(-1, 1).acos()
        * 45
        / torch.pi
    )
    miss = (d >= 3) | (a >= 10)
    bad = [int(miss[group == i].sum()) for i in range(3)]
    big = [int((d[group == i] > 10).sum()) for i in range(3)]
    print("errors", bad, "gross", big, flush=True)
    total = sum(
        max(0, fail - limit) for fail, limit in zip(bad, (15, 15, 30), strict=True)
    )
    return total + 3 * max(0, sum(big) - 6), sum(bad)


def model():
    v = view()
    m = Focus()
    m.load_state_dict(read("k53"))
    return v, m, v.appearance.keys.detach().clone()


def fit():
    torch.manual_seed(462999)
    modules = model()
    groups = []
    for test in (False, True):
        old, y = dataset("dev" if test else "train")
        known = extract(*modules, [(old[:, 1], y, None)])
        other = extract(*modules, rendered(test))
        groups.append(bundle([known, other]))
    torch.save(groups, ROOT / "k55-signals.pt")
    (x, y, _), dev = groups
    best = quality(None, dev)
    last = 0
    eligible = torch.nonzero(y[:, :2].norm(dim=1) < 1.9)[:, 0]
    m = Match()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for it in range(1, 1001):
        ids = eligible[torch.randint(len(eligible), (128,))]
        out = m(x[ids])
        loss = F.smooth_l1_loss(out, y[ids], beta=0.15)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("step", it, end=" ")
            result = quality(m, dev)
            if result < best:
                last, best = it, result
                torch.save(m.state_dict(), OUT / "k55.pt")
            if best[0] == 0 or it - last >= 200:
                break
    print("best", last, best, "gate", best[0] == 0, flush=True)
    if last:
        print(checksum(OUT / "k55.pt"), flush=True)


def evaluate(digest):
    if digest != checksum(OUT / "k55.pt"):
        raise ValueError("Reference readout changed")
    m = Match()
    m.load_state_dict(read("k55"))
    x, y = dataset("trio-dev")
    dev = extract(*model(), [(x[:, 1], y, prints(2))])
    quality(None, dev)
    quality(m, dev)


if __name__ == "__main__":
    prepare()
    p = ArgumentParser()
    p.add_argument("--evaluate")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        fit()
