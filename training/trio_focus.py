"""Measure and refine first wrist proposals with a wider neural receptive field."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from training.kit_data import OUT, dataset, prepare
from training.kit_foreign_hand import DATA
from training.neural_priority import SITES
from training.trio_projection import encode, rows
from training.trio_reference import prints
from training.trio_transfer import read


class Focus(nn.Module):
    """Outputs a displacement and quadrature features relative to live attention."""

    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.decode = nn.Sequential(
            nn.Linear(64 * 3 * 3 + 2, 96), nn.SiLU(), nn.Linear(96, 4)
        )

    def forward(self, rgb, initial):
        z = self.read(rgb)
        return self.decode(torch.cat([z, initial], 1)) + F.pad(initial, (2, 0))


@torch.no_grad()
def proposals(view, frames, labels, unknown=False):
    items = []
    absent = 0
    for z, t in zip(frames.split(8), labels.split(8), strict=True):
        frame = (z.float() / 255 - 0.55) * 3
        if not unknown:
            a, ix, h, _, _ = view.retrieve(frame)
            response = torch.cat([SITES[ix] + h[:, :, 1:3] * 0.008, h[:, :, 3:]], -1)
            ids = t[:, :, 4].long()
            out = (a @ response).gather(1, ids[:, :, None].expand(-1, -1, 4))
        else:
            # Evaluation only. Among all outputs, score the highest-confidence
            # one near each object, as in K46. Never a real control input.
            h = view.propose(frame).flatten(2).transpose(1, 2)
            xy = SITES + h[:, :, 1:3] * 0.008
            d = torch.cdist(
                t[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist"
            )
            absent += int(((d.amin(-1) > 0.008) & (t[:, :, 4] < 0)).sum())
            ix = (h[:, None, :, 0] - (d > 0.008) * 1000).argmax(-1)
            out = torch.cat([xy, h[:, :, 3:]], -1).gather(
                1, ix[:, :, None].expand(-1, -1, 4)
            )
        items.append(out)
    print(
        "first estimates",
        len(labels),
        "unknown",
        unknown,
        "unavailable",
        absent,
        flush=True,
    )
    return torch.cat(items)


def crop(source, center, theta):
    rotation = torch.stack(
        [theta.cos(), theta.sin(), -theta.sin(), theta.cos()], -1
    ).unflatten(-1, (2, 2))
    t = torch.arange(32) - 15.5
    support = torch.stack(torch.meshgrid(t, t, indexing="xy"), -1)
    grid = (support.flatten(0, 1) @ rotation).reshape(-1, 32, 32, 2)
    p = (center - torch.tensor([0.02, -0.16])) / 0.002
    x = F.grid_sample(
        source.float() / 255, (grid + p[:, None, None] - 79.5) / 80, align_corners=False
    )
    return (x - 0.55) * 3, rotation


def train_sample(data):
    x, y, start = data
    i = torch.randint(len(y), (64,))
    j = torch.randint(4, (64,))
    t = y[i, j]
    if start is not None:
        p = start[i, j, :2]
        r = (p - t[:, :2]).norm(dim=-1, keepdim=True)
        p = torch.where(r < 0.008, p, t[:, :2])
    else:
        p = t[:, :2]
    strength = torch.rand(len(i), 1) * 0.0045 + 0.0004
    p = p + (2 * torch.rand_like(p) - 1) * strength
    theta = (torch.rand(len(i)) - 0.5) * 6.2831853
    theta[::2] = 0
    rgb, rotation = crop(x[i], p, theta)
    delta = (t[:, :2] - p)[:, None] @ rotation.transpose(1, 2)
    yaw = 4 * (t[:, 3] - theta)
    guess = yaw + torch.randn_like(yaw) * 0.55
    axis = torch.stack([guess.cos(), guess.sin()], 1)
    if start is not None:
        axis[::2] = start[i, j, 2:][::2]
    target = torch.cat(
        [delta.squeeze(1) / 0.004, torch.stack([yaw.cos(), yaw.sin()], 1)], 1
    )
    return rgb, axis, target


@torch.no_grad()
def measure(m, data, unknown):
    x, y, start = data
    d = (y[:, :, :2] - start[:, :, :2]).norm(dim=-1)
    current = start.clone()
    if m is not None:
        for i in range(0, len(y), 8):
            pack = slice(i, i + 8)
            guess = start[pack].flatten(0, 1)
            rgb, _ = crop(
                x[pack].repeat_interleave(4, 0), guess[:, :2], torch.zeros(len(guess))
            )
            refined = m(rgb, guess[:, 2:]).unflatten(0, (-1, 4))
            current[pack, :, :2] += refined[:, :, :2] * 0.004
            current[pack, :, 2:] = refined[:, :, 2:]
    delta = (y[:, :, :2] - current[:, :, :2]).norm(dim=-1)
    angle = (
        (torch.atan2(current[:, :, 3], current[:, :, 2]) - 4 * y[:, :, 3])
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    miss = (delta >= 0.003) | (angle >= 10)
    ids = y[:, :, 4].long()
    if unknown:
        miss |= d > 0.008
        return [int((miss & (ids < 0)).sum())]
    return [int((miss & (ids // 4 == i)).sum()) for i in range(3)] + [
        int((delta > 0.010).sum())
    ]


def score(m, dev):
    a, b, _, large = measure(m, dev[0], False)
    n = measure(m, dev[1], True)[0]
    print("known, gross, novel", a, b, large, n, flush=True)
    return max(0, a - 15) + max(0, b - 15) + 3 * max(0, large - 3) + max(
        0, n - 11
    ), n + a + b


def view():
    v = load(OUT / "k34.pt").act.attention
    v.propose.load_state_dict(read("k46"))
    return v


def fit():
    torch.manual_seed(385261)
    v = view()
    x, y, a, b = torch.load(DATA, weights_only=True, mmap=True)
    k, t = dataset("dev")
    dev = [(k[:, 1], t, proposals(v, k[:, 1], t)), (a, b, proposals(v, a, b, True))]
    best = score(None, dev)
    old, label = dataset("train")
    train = [(old[:, 1], label, None), (x, y, proposals(v, x, y, True))]
    m = Focus()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0016)
    last = 0
    for it in range(1, 1801):
        rgb, axis, target = train_sample(train[int(it % 3 != 0)])
        err = m(rgb, axis) - target
        loss = F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.23)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it in (800, 1400):
            opt.param_groups[0]["lr"] *= 0.4
        if it % 100 == 0:
            print("update", it, end=" ")
            result = score(m, dev)
            if result < best:
                last, best = it, result
                torch.save(m.state_dict(), OUT / "k49.pt")
            if best[0] == 0 or it - last >= 400:
                break
    print("best", last, best, "gate", best[0] == 0, flush=True)
    if last:
        print(checksum(OUT / "k49.pt"), flush=True)


def evaluate(digest):
    if digest != checksum(OUT / "k49.pt"):
        raise ValueError("Focus weights changed")
    v = view()
    extra = encode(F.linear(rows(prints(2)), read("k45")[1]))
    v.appearance.keys = nn.Parameter(torch.cat([v.appearance.keys, extra]))
    x, y = dataset("trio-dev")
    dev = x[:, 1], y, proposals(v, x[:, 1], y)
    m = Focus()
    m.load_state_dict(read("k49"))
    print("on dogs", measure(m, dev, False))


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        fit()
