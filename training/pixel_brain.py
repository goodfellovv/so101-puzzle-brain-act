"""Distil outcome, command and single-cube choices into a top-only policy."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import ADVANCE, CONTINUE, RETRY, SKIP, PixelBrain, hot
from task import COMMANDS, GOALS
from training.pixel_data import ROOT


def choices(m):
    texts = []
    for f, cmd in COMMANDS.items():
        texts.append((m.encode(cmd), GOALS[f][0][1]))
    opt = torch.optim.AdamW(m.instruction.parameters(), lr=0.015)
    x = torch.stack([r[0] for r in texts])
    y = torch.tensor([r[1] for r in texts])
    for i in range(160):
        logits = m.instruction(x)
        if (
            torch.equal(logits.argmax(-1), y)
            and logits.softmax(-1).amax(-1).min() > 0.99
        ):
            break
        opt.zero_grad()
        F.cross_entropy(logits, y).backward()
        opt.step()
    print("faces", m.instruction(x).argmax(-1).tolist())
    entries = []
    for face, flags in itertools.product(
        range(6), itertools.product(range(2), repeat=8)
    ):
        index = next((k for k in range(4) if not flags[k] and not flags[k + 4]), 4)
        entries.append(
            (
                torch.cat([torch.tensor(flags), hot(face, 6)]),
                [index, index % 4, face, 0],
            )
        )
    x = torch.stack([e[0] for e in entries])
    y = torch.tensor([e[1] for e in entries])
    opt = torch.optim.AdamW(m.select.parameters(), lr=0.024)
    for it in range(400):
        z = x.clone()
        z[:, :4] = z[:, :4] * 0.82 + torch.rand(len(x), 4) * 0.18
        parts = m.select(z).split([5, 4, 6, 4], -1)
        if it % 10 == 0 and torch.equal(
            torch.stack([a.argmax(-1) for a in parts], 1), y
        ):
            print("selections", len(y), it)
            break
        opt.zero_grad()
        sum(F.cross_entropy(a, t) for a, t in zip(parts, y.T)).backward()
        opt.step()


def history(m, longer=False):
    opt = torch.optim.AdamW(m.outcome.parameters(), lr=0.023)
    for i in range(900):
        x = torch.rand(512, 5)
        x[:, 0] *= 7.5 if longer else 5.8
        x[:, 1] = x[:, 1].square()
        x[:, 2] = x[:, 2].square()
        x[:, 3] = torch.randint(3, (len(x),)) / 2
        y = torch.full((len(x),), CONTINUE)
        # Training-only failed windows. A mobile arm without cube progress is a negative.
        failed = ((x[:, 0] > 1.03) & (x[:, 1] < 0.175)) | (
            x[:, 0] > (6.72 if longer else 5.36)
        )
        y[failed] = RETRY
        y[failed & (x[:, 3] > 0.75)] = SKIP
        y[(x[:, 2] > (0.72 if longer else 0.82)) & (x[:, 0] > 0.3)] = ADVANCE
        pred = m.outcome(x)
        opt.zero_grad()
        F.cross_entropy(pred, y).backward()
        opt.step()
    for changed in [0.0, 1.0]:
        for retry in [0, 1, 2]:
            seq = torch.tensor(
                [[age / 50, changed, 0.0, retry / 2, changed] for age in range(400)]
            )
            labels = m.outcome(seq).argmax(1)
            k = int((labels != 0).nonzero()[0])
            print(
                "motion,retries",
                changed,
                retry,
                "decision",
                int(labels[k]),
                "tick",
                k * 5,
            )


def verify(m):
    raw = np.load(ROOT / "board.npy", mmap_mode="c")
    y = torch.tensor(np.load(ROOT / "board_label.npy")).long()
    cells = []
    with torch.no_grad():
        for i in range(0, len(y), 32):
            top = torch.from_numpy(raw[i : i + 32]).permute(0, 3, 1, 2).float() / 255
            cells.append(m.board.cells(top))
    cells = torch.cat(cells)
    n = len(y) - 200
    with torch.no_grad():
        for c in range(4):
            for f in range(6):
                idx = (
                    (y[:n, c, 0] == f) & (y[:n, c, 1] == 1) & (torch.arange(n) % 5 != 1)
                )
                m.board.prototype[c, f].copy_(cells[:n, c][idx].median(0).values)
    a = cells.flatten(0, 1)
    f, t, kind = y.flatten(0, 1).T
    pos = torch.arange(len(a)) % 4
    opt = torch.optim.AdamW(m.board.verify.parameters(), lr=0.003)
    for it in range(900):
        idx = torch.randint(n * 4, (128,))
        side = (
            f[idx]
            + torch.where(
                torch.rand(len(idx)) < 0.2, torch.randint(1, 6, (len(idx),)), 0
            )
        ) % 6
        pairs = torch.stack([a[idx], m.board.prototype.detach()[pos[idx], side]], 1)
        pred = m.board.compare(pairs)
        loss = F.binary_cross_entropy_with_logits(
            pred, (t[idx] * (f[idx] == side)).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 300 == 299:
            with torch.no_grad():
                sel = torch.arange(n * 4, len(a))
                scores = m.board.compare(
                    torch.stack([a[sel], m.board.prototype[pos[sel], f[sel]]], 1)
                ).sigmoid()
                error = (scores > 0.5) != t[sel].bool()
                print(
                    "valid by group",
                    it,
                    [
                        (int(error[kind[sel] == j].sum()), int((kind[sel] == j).sum()))
                        for j in range(7)
                    ],
                )
    # Counterfactual unchanged, hand occlusion and removed-target pairs.
    p = cells.reshape(-1, 3, 24, 24)[:, :, 3:21, 3:21]
    p = F.interpolate(p, (12, 12), mode="bilinear")
    opt = torch.optim.AdamW(m.board.motion.parameters(), lr=0.006)

    def cases(lo, hi):
        j = torch.randint(lo, hi, (128,))
        x = p[j]
        b = x.clone() + torch.randn_like(x) * 0.015
        y = torch.randint(2, (len(j),))
        b[y == 1] = torch.tensor([0.84, 0.76, 0.64])[None, :, None, None]
        # Render occluders for this auxiliary loss only.
        edge = torch.rand(len(j), 1, 1, 1) * 18 - 3
        mask = torch.arange(12)[None, None, None, :] < edge
        mask = mask & (y == 0)[:, None, None, None]
        b = torch.where(mask, torch.rand_like(b) * 0.13, b)
        return (b - x).abs().flatten(1) * 3, y

    for _ in range(200):
        x, t = cases(0, n * 4)
        opt.zero_grad()
        F.cross_entropy(m.board.motion(x), t).backward()
        opt.step()
    x, t = cases(n * 4, len(p))
    print("movement correct", int((m.board.motion(x).argmax(1) == t).sum()), len(t))


def train():
    torch.manual_seed(5924)
    brain = PixelBrain()
    brain.attention.load_state_dict(
        torch.load("checkpoints/pixel-eyes.pt", weights_only=True)
    )
    with torch.no_grad():
        grid = np.load(ROOT / "top_grid.npz")
        brain.board.boxes.copy_(torch.from_numpy(grid["boxes"]))
        brain.attention.grid.copy_(torch.from_numpy(grid["grid"]))
        brain.attention.mix.zero_()
    choices(brain)
    history(brain)
    verify(brain)
    torch.save(
        {
            "brain": brain.state_dict(),
            "act": torch.load("checkpoints/pixel-act.pt", weights_only=True),
        },
        "checkpoints/pixel-v1.pt",
    )


if __name__ == "__main__":
    train()
