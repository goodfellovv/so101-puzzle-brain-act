"""Sensor classifier trained only on paired obstruction experiments and demonstrations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS


class Resistance(nn.Module):
    def __init__(self):
        super().__init__()
        self.sensor = nn.Sequential(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 2)
        )

    def forward(self, target, previous, q):
        error = (target - q).abs()
        speed = (q - previous).abs()
        channels = torch.stack(
            [error[:, :5].amax(1), speed[:, :5].amax(1), error[:, 5], speed[:, 5]], 1
        )
        features = torch.cat([(channels * 1000).asinh(), q[:, 5:], target[:, 5:]], 1)
        return self.sensor(features)


def data(kind):
    with np.load(DATA / f"u94-{kind}.npz") as f:
        yes, no = [], []
        for n, pair in enumerate(f["result"]):
            for m, (held, jam, steps) in enumerate(pair):
                trace = torch.from_numpy(f[f"q{n:02d}_{m}"]).float()
                assert len(trace) == steps
                if jam:
                    yes.append(trace)
                if held or not m:
                    no.append(trace)
    return torch.stack(yes), torch.cat(no)


def demonstrations():
    t = torch.tensor(np.load("data/closed/attention.npy")).float()
    return t[:, 1:]


@torch.no_grad()
def measure(model, valid, original):
    z, n = valid
    response = model(*z.flatten(0, 1).chunk(3, 1)).argmax(1).view(z.shape[:2])
    detected = response[:, :160].any(1)
    first = (response.float().argmax(1))[detected]
    early = int((first < 25).sum())
    wrong = [int(model(*x.chunk(3, 1)).argmax(1).sum()) for x in [n, original]]
    found = int(detected.sum())
    return (found, *wrong, early), (not sum(wrong) and not early and found >= 15)


def fit():
    prepare()
    torch.manual_seed(8466883)
    path = MODELS / "u95.pt"
    if path.exists():
        raise FileExistsError(path)
    net = Resistance()
    p, n = data("train")
    good = demonstrations()
    validation = data("dev")
    warm = p[:, -12:].flatten(0, 1)
    normal = torch.cat([good[::2], n])
    print(
        "steady, regular, held out blocked, held out regular",
        len(warm),
        len(normal),
        len(validation[0]),
        len(validation[1]),
        flush=True,
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    best = None
    last = 0
    for i in range(1, 1001):
        ids = torch.randint(len(normal), (256,))
        stuck = torch.randint(len(warm), (48,))
        sample = torch.cat([normal[ids], warm[stuck]])
        labels = torch.cat([torch.zeros(len(ids)), torch.ones(len(stuck))]).long()
        x = sample + torch.randn_like(sample) * 0.00008
        loss = F.cross_entropy(net(*x.chunk(3, 1)), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 25 == 0:
            s, passed = measure(net, validation, good)
            key = (int(passed), s[0] - sum(s[1:]), s[0])
            if best is None or key > best:
                last, best = i, key
                torch.save(net.state_dict(), path)
            print(
                i,
                "detected, false dev, false demonstrations, premature",
                s,
                "passed",
                passed,
                flush=True,
            )
            if passed or i - last >= 250:
                break
    print("chosen", last, checksum(path), "passed", bool(best[0]), flush=True)


if __name__ == "__main__":
    fit()
