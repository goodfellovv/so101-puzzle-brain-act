"""U313. Train a GRU from sequences of local and contextual visual features."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import mlp
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_motion_clips import CLIPS, DEV, TRAIN
from training.unseen_moved_audit import TEMP, data
from training.unseen_return_replay import valid
from training.unseen_return_vote import model
from training.unseen_texture import read

PATH = MODELS / "u313.pt"


class MotionTokens(nn.Module):
    """Keep local appearance, learned spatial comparison, and both sets of logits."""

    def __init__(self, local, view):
        super().__init__()
        self.local = local
        self.view = view

    def forward(self, current, ref):
        change = (current - ref).abs().mean(1)
        local = self.local.classify[:2](change.flatten(1))
        a = self.local.classify[2](local)
        delta = (current - ref) * 4
        spatial = self.view.encode[:-1](
            torch.cat([(current - 0.5) * 2, (ref - 0.5) * 2, delta, delta.abs()], 1)
        )
        b = self.view.encode[-1](spatial)
        z = torch.cat([a[:, 0:1] - a[:, 1:2], b[:, 0:1] - b[:, 1:2]], 1)
        return torch.cat(
            [(z / 6).tanh(), z.tanh(), (local / 4).tanh(), (spatial / 4).tanh()], 1
        )


class MotionOpportunity(nn.Module):
    def __init__(self):
        super().__init__()
        self.sense = nn.Sequential(
            nn.Linear(84, 32), nn.SiLU(), nn.Linear(32, 8), nn.Tanh()
        )
        self.gru = nn.GRU(13, 16, batch_first=True)
        self.head = mlp(16, 24, 2)

    def forward(self, sequence, hidden):
        features = self.sense(sequence[..., :84])
        tokens = torch.cat([features, sequence[..., :4], sequence[..., 84:]], -1)
        out, state = self.gru(tokens, hidden[None])
        return self.head(out), state[0]


def tokens():
    m = model()
    return MotionTokens(m.local, m.view).eval().requires_grad_(False)


@torch.no_grad()
def encode(encoder, clips):
    frames = clips.permute(0, 1, 4, 2, 3)
    refs = frames[:, :1].expand_as(frames)
    return torch.cat(
        [
            encoder(a.float() / 255, b.float() / 255)
            for a, b in zip(
                frames.flatten(0, 1).split(48),
                refs.flatten(0, 1).split(48),
                strict=True,
            )
        ]
    ).unflatten(0, (len(frames), frames.size(1)))


def embed():
    encoder = tokens()
    for i in range(16):
        seed = TRAIN if i < 12 else DEV
        src = CLIPS / f"{seed}-{i % 12:02d}.npz"
        target = src.with_suffix(".pt")
        if not target.exists():
            with np.load(src) as clip:
                x = encode(encoder, torch.from_numpy(clip["frames"]))
                y = torch.from_numpy(clip["ready"])
            assert x.shape == (24, 51, 84) and y.shape == (24,)
            blob = (x, y)
            tmp = target.with_suffix(".tmp")
            torch.save(blob, tmp)
            tmp.rename(target)
        print(i, checksum(src), checksum(target), flush=True)


def dataset(seed):
    items = [read(p) for p in sorted(CLIPS.glob(f"{seed}-*.pt"))]
    x, y = [torch.cat(s) for s in zip(*items, strict=True)]
    assert len(x) == len(y) == (288 if seed == TRAIN else 96)
    return x, y


def first(head, x):
    return head(
        F.pad(x[:, :1], (0, 1)), torch.zeros(len(x), getattr(head, "width", 16))
    )[0][:, 0]


def sequence(head, x):
    return head(
        F.pad(x, (0, 1), value=1), torch.zeros(len(x), getattr(head, "width", 16))
    )[0]


def batch(net, inputs, n=24):
    x, y = inputs
    ix = torch.randint(len(x), (n,))
    x, y = x[ix], y[ix]
    initial = first(net, x)
    # Resample demonstrations in training only. No clock or progress value is supplied.
    m = int(torch.randint(6, 42, ()))
    hold = int(torch.randint(2, 17, ()))
    begin = torch.zeros(n, hold, dtype=torch.long)
    leave = torch.randint(1, 16, (n, 12)).sort(1).values
    away = torch.randint(16, 26, (n, m))
    back = torch.randint(26, 51, (n, 31)).sort(1).values
    end = torch.full((n, 19), 50)
    indices = torch.cat([begin, leave, away, back, end], 1)
    view = x[torch.arange(n)[:, None], indices]
    target = (indices >= y[:, None] + 1).float().cumsum(1)
    labels = (target > 7).long()
    prediction = sequence(net, view)
    weight = torch.where((target > 2) & (target < 11), 0.16, 1.0)
    cost = F.cross_entropy(prediction.transpose(1, 2), labels, reduction="none")
    start = F.cross_entropy(initial, torch.ones(n, dtype=torch.long))
    return (weight * cost).mean() + 0.3 * start


@torch.no_grad()
def decisions(net, inputs):
    x, y = inputs
    correct_start = int((first(net, x).argmax(1) == 1).sum())
    views = torch.cat([x[:, 1:], x[:, -1:].expand(-1, 18, -1)], 1)
    out = sequence(net, views).argmax(2)
    t = torch.where(out.any(1), out.argmax(1), len(views[0]))
    late = int((t >= views.size(1)).sum())
    premature = int((t < y).sum())
    return correct_start, premature, late


def train():
    assert not PATH.exists()
    torch.manual_seed(1371301)
    train, dev = dataset(TRAIN), dataset(DEV)
    net = MotionOpportunity()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best, last = 10000, 0
    for step in range(1, 801):
        net.train()
        objective = batch(net, train)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 20:
            continue
        net.eval()
        starts, early, missing = decisions(net, dev)
        cost = 96 - starts + 3 * early + missing
        print(step, "starts, early, missed", starts, early, missing, flush=True)
        if cost < best:
            best, last = cost, step
        if starts == 96 and early == 0 and missing <= 1:
            torch.save(net.state_dict(), PATH)
            print("trained", True, checksum(PATH), flush=True)
            return
        if step - last >= 140:
            break
    print("trained", False, flush=True)


def load_gate():
    net = MotionOpportunity()
    net.load_state_dict(read(PATH))
    return net.eval()


def written(encoder, net, patches):
    x = encode(encoder, torch.from_numpy(patches)[None])
    assert int(first(net, x).argmax(1)) == 1
    answer = sequence(net, x[:, 1:]).argmax(2)[0]
    selected = torch.where(answer > 0)[0]
    return int(selected[0] + 1) if len(selected) else None


@torch.inference_mode()
def interval(gate=None):
    enc = tokens()
    if gate is None:
        gate = load_gate()
    ok = 0
    for i in range(12):
        row, q, _, _, final = data(i)
        with np.load(TEMP / f"interval{i:02}.npz") as f:
            states = np.concatenate([q, f["extra"]])
            tick = written(enc, gate, f["patches"])
        np.testing.assert_array_equal(states[-1], final)
        prior = row["ticks"] - 1
        good = valid(states, tick, states[0])
        ok += int(good is True and abs(tick - prior) <= 18)
        print(i, prior, tick, good, flush=True)
    print("verified", ok, "passed", ok == 12, flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("embed", "train", "interval"))
    args = p.parse_args()
    {"embed": embed, "train": train, "interval": interval}[args.job]()
