"""Recurrent resistance recognition from planned and observed motion histories."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_stall import demonstrations


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(6, 16), nn.SiLU())
        self.memory = nn.GRU(16, 12, batch_first=True)
        self.score = nn.Linear(12, 2)

    def forward(self, target, previous, q, h=None):
        error = (target - q).abs()
        speed = (q - previous).abs()
        channels = torch.stack(
            [
                error[..., :5].amax(-1),
                speed[..., :5].amax(-1),
                error[..., 5],
                speed[..., 5],
            ],
            -1,
        )
        features = torch.cat(
            [(channels * 1000).asinh(), q[..., 5:], target[..., 5:]], -1
        )
        state, memory = self.memory(self.encode(features), h)
        return self.score(state), memory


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
    return torch.stack(yes), no


def pack(clips):
    lengths = torch.tensor([len(clip) for clip in clips])
    return pad_sequence(clips, batch_first=True), torch.arange(lengths.max())[
        None, :
    ] < lengths[:, None]


def old():
    z = demonstrations()
    indices = (z[:-1, 12:] != z[1:, 6:12]).any(1).nonzero().flatten() + 1
    return list(torch.tensor_split(z, indices))


@torch.no_grad()
def measure(net, dev, normal, standard):
    def values(x):
        return net(*x.chunk(3, -1))[0].argmax(2)

    hit = values(dev)
    found = int(hit[:, :160].any(1).sum())
    premature = int(hit[:, :25].any(1).sum())
    wrong = [int(values(x)[keep].sum()) for x, keep in (normal, standard)]
    return (found, *wrong, premature), bool(
        found >= 15 and not sum(wrong) and not premature
    )


def fit():
    prepare()
    torch.manual_seed(598104)
    path = MODELS / "u96.pt"
    if path.exists():
        raise FileExistsError(path)
    net = History()
    p, neg = data("train")
    dev, val = data("dev")
    prior = old()
    normal, standard = pack(val), pack(prior)
    negative = torch.cat([t.unfold(0, 20, 3).transpose(1, 2) for t in neg + prior])
    positive = p[:, -45:].unfold(1, 20, 2).transpose(-1, -2).flatten(0, 1)
    print("positive, negative", len(positive), len(negative), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    best = None
    last = 0
    for i in range(1, 601):
        n = negative[torch.randint(len(negative), (160,))]
        a = positive[torch.randint(len(positive), (32,))]
        x = torch.cat([n, a])
        x = x + torch.randn_like(x) * 0.00008
        y, _ = net(*x.chunk(3, -1))
        labels = torch.cat(
            [
                torch.zeros(len(n), 20, dtype=torch.long),
                torch.ones(len(a), 20, dtype=torch.long),
            ]
        )
        logits = torch.cat([y[: len(n)].flatten(0, 1), y[len(n) :, -4:].flatten(0, 1)])
        guide = torch.cat([labels[: len(n)].flatten(), labels[len(n) :, -4:].flatten()])
        loss = F.cross_entropy(logits, guide, weight=torch.tensor([1.0, 4.0]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if not i % 25:
            s, passed = measure(net, dev, normal, standard)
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
            if passed or i - last >= 150:
                break
    print("chosen", last, checksum(path), "passed", bool(best[0]), flush=True)


if __name__ == "__main__":
    fit()
