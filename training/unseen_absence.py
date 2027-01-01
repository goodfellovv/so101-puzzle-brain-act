"""Curriculum of named and unknown print banks. Never uses eval kit pixels."""

import torch
from torch.nn import functional as F

from evaluate import checksum
from library_scene import ROOT
from reference_policy import load
from training.kit_data import OUT, prepare
from training.kit_reject import CACHE
from training.trio_inventory import objective
from training.trio_transfer import evidence
from training.unseen_grip_data import DATA, MODELS


@torch.no_grad()
def negative(b, dev):
    saved = DATA / f"foreign-{dev}.pt"
    if saved.is_file():
        return torch.load(saved, weights_only=True)
    data = []
    n = 4 if dev else 8
    for i in range(n):

        def read(j):
            return torch.load(ROOT / f"k54-{dev}-{j}.pt", weights_only=True, mmap=True)

        rgb, t, bank = read(i)
        keys = bank.clone()
        # A collection appears in the frame but not in the reference bank.
        hidden = 1 + i % 2
        sl = slice(24 * hidden, 24 * (hidden + 1))
        keys[sl] = read((i + 1) % n)[2][sl]
        b.view.appearance.keys.copy_(keys)
        x, y = evidence(b, rgb, t)
        y[:, hidden] = 0
        data.append((x, y))
        print("collected", dev, i, len(y), flush=True)
    values = tuple(torch.cat(v) for v in zip(*data, strict=True))
    torch.save(values, saved)
    return values


def loss(head, pair, n):
    x, y = pair
    w = 1.0 + 2.0 * (y.sum((-1, -2)) == 1).float()
    ix = torch.multinomial(w, n, replacement=True)
    pred, number = head.decode(x[ix])
    truth = y[ix]
    empty = truth.sum(-1, True) == 0
    coeff = torch.where(empty, 0.54, 1.0)
    presence = F.binary_cross_entropy_with_logits(
        pred, truth, reduction="none", pos_weight=torch.tensor(1.7)
    )
    return (coeff * presence).mean() + 0.45 * F.cross_entropy(
        number.flatten(0, 1), truth.sum(-1).long().flatten()
    )


@torch.no_grad()
def metrics(head, dev):
    results = []
    for group, (x, y) in enumerate(dev):
        z = [head.decode(v) for v in x.split(16)]
        p, n = (torch.cat(v) for v in zip(*z, strict=True))
        good = ((p > 0) == y.bool()).all(-1) & (n.argmax(-1) == y.sum(-1))
        if group:
            y, good = y[:, 1:], good[:, 1:]
        full = y.sum(-1) == 4
        results.append(
            (int(good.sum()), int(good[full].sum()), int(good.numel()), int(full.sum()))
        )
    return results


def train():
    prepare()
    torch.manual_seed(7366819)
    b = load(OUT / "k56.pt").brain
    head = b.inventory
    x, y, v, t, a, r, _, _ = torch.load(CACHE, weights_only=True, mmap=True)
    mixed, dev = [
        torch.load(ROOT / f"k48-{i}.pt", weights_only=True, mmap=True) for i in (0, 1)
    ]
    neg, blind = [negative(b, i) for i in (0, 1)]
    data = [(v, t), dev, blind]
    opt = torch.optim.AdamW(head.parameters(), lr=0.0014)
    dest = MODELS / "u13.pt"
    if dest.exists():
        raise FileExistsError(dest)
    best, last = None, 0
    for i in range(501):
        if i % 25 == 0:
            metric = metrics(head, data)
            if i == 0:
                baseline = metric
            gains = [z[0] - w[0] for z, w in zip(metric, baseline, strict=True)]
            full = sum(z[1] for z in metric) - sum(z[1] for z in baseline)
            gate = gains[2] >= 4 and min(gains[:2]) >= -2 and full >= 0
            rank = (int(gate), 2 * gains[2] + sum(gains[:2]) + 2 * full)
            print(i, metric, "gain", gains, full, "pass", gate, flush=True)
            if best is None or rank > best:
                best, last = rank, i
                torch.save(head.state_dict(), dest)
            if i - last >= 125 or all(z[0] / z[2] >= 0.98 for z in metric) or i == 500:
                break
        w = loss(head, neg, 56 if i < 60 else 36)
        w += (
            objective(head, mixed, 40)
            + 0.72 * objective(head, (x, y), 32)
            + 0.18 * objective(head, (a, r), 16)
        )
        opt.zero_grad()
        w.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2)
        opt.step()
    print("chosen", last, best, checksum(dest))


if __name__ == "__main__":
    train()
