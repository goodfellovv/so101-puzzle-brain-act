"""Fit the image verifier on correct placements and near misses in historical data."""

import torch
from torch.nn import functional as F

from brain_act.neural import LocalBoard
from evaluate import checksum
from library_scene import ROOT
from texture_policy import TextureVerifier
from training.kit_data import prepare
from training.trio_cells import references
from training.trio_reference import prints
from training.unseen_grip_data import MODELS


def read(path):
    return torch.load(path, weights_only=True, mmap=True)


def data(dev, ref):
    stem = "dev" if dev else "train"
    x, y = read(ROOT / f"k66-{stem}.pt")
    pair = torch.stack([x, ref[torch.arange(len(x)) % 18]], 2).flatten(0, 1)
    return (pair, y.flatten()), read(ROOT / f"k47-{int(dev)}.pt")


@torch.no_grad()
def cache(model, group):
    images, states = group
    features = []
    for batch in images.split(24):
        a, b = batch.unbind(1)
        features.append(model.features(torch.cat([a, b, 4 * (a - b)], 1)))
    return torch.cat(features), states


@torch.no_grad()
def measure(model, held):
    results = []
    for i, (x, y) in enumerate(held):
        hit = torch.cat([model.classify(batch) for batch in x.split(48)]).flatten() > 0
        groups = [y == k for k in range(5 if i == 0 else 3)]
        if i:
            groups.append(y >= 3)
        results.extend(float(hit[mask].float().mean()) for mask in groups)
    center, edge, shift, yaw, empty, original, off, _, wrong = results
    penalties = [
        0.99 - center,
        0.92 - edge,
        shift - 0.19,
        yaw - 0.256,
        empty - 0.01,
        0.99 - original,
        off - 0.1613,
        wrong - 0.01,
    ]
    failure = sum(max(0, x) for x in penalties)
    risk = shift + off + 2 * (empty + wrong) + 0.3 * yaw - center - original - edge
    return (failure, risk), [round(x, 4) for x in results]


def train():
    prepare()
    torch.manual_seed(893168)
    dest = MODELS / "u21.pt"
    if dest.exists():
        raise FileExistsError(dest)
    weights = read(MODELS / "u14.pt")["verifier"]
    weights["judge.0.weight"] = F.pad(weights["judge.0.weight"], (0, 50))
    m = TextureVerifier(LocalBoard().verify).eval()
    m.load_state_dict(weights)
    ref = references(torch.cat([prints(i) for i in range(3)]))
    held = [cache(m, group) for group in data(True, ref)]
    best, initial = measure(m, held)
    print("baseline", initial, best, flush=True)
    training = [cache(m, group) for group in data(False, ref)]
    opt = torch.optim.AdamW(m.judge.parameters(), lr=0.0012)
    last = 0
    for i in range(1, 1201):
        inputs = []
        for (x, y), num, ok in zip(training, (96, 64), (1, 0), strict=True):
            ids = torch.randint(len(y), (num,))
            inputs.append((x[ids], (y[ids] <= ok).float()))
        batch, target = (torch.cat(z) for z in zip(*inputs, strict=True))
        pred = m.classify(batch).flatten()
        loss = F.binary_cross_entropy_with_logits(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 25 == 0:
            metric, values = measure(m, held)
            print(i, values, metric, flush=True)
            if metric < best:
                best, last = metric, i
                torch.save(m.judge.state_dict(), dest)
            if best[0] == 0 or i - last >= 250:
                break
    print(
        "best",
        last,
        "passed",
        best[0] == 0,
        checksum(dest) if last else None,
        flush=True,
    )


if __name__ == "__main__":
    train()
