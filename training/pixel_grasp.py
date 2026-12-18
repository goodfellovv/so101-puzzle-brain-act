"""Fit ACT's latent in-hand codebook and the wrist outcome heads from scratch."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import Grasp
from training.pixel_data import ROOT
from training.train_brain import ALL, BASES, TRANSFORMS, Z, adjust_scores, oh, token


def fit(module, pairs):
    x, y = zip(*pairs)
    x = torch.tensor(np.array(x)).float()
    y = torch.tensor(y).long()
    opt = torch.optim.AdamW(module.parameters(), lr=0.025)
    for it in range(500):
        p = module(x)
        if torch.equal(p.argmax(1), y):
            print("learned", len(x), it)
            return
        opt.zero_grad()
        F.cross_entropy(p, y).backward()
        opt.step()
    raise ValueError("missed orientation transition")


def curriculum(m, robust=False):
    intent = []
    for f, k in itertools.product(range(6), range(24)):
        intent.append((np.r_[oh(6, f), oh(24, k)], token(ALL[k] @ BASES[f])))
    fit(m.intent, intent)
    w = {"quality": np.zeros((4, 3, 3))}
    data = np.vstack([np.load(f"data/place{p}.npz")["x"] for p in (0, 8)])
    for c, g, h in itertools.product(range(4), range(-1, 2), range(-1, 2)):
        prev = np.where(data[:, 3] == 9, data[:, 2], data[:, 3])
        sel = data[(data[:, 1] % 4 == c) & (prev == g) & (data[:, 4] == h)]
        w["quality"][c, g + 1, h + 1] = (
            (
                6 * (len(sel) / (6 if c == 3 else 8) - 1)
                - 0.05 * sel[:, -1].mean()
                - 0.08 * np.linalg.norm(sel[:, 12:14].std(0))
            )
            if len(sel) >= 4
            else -100.0
        )
    adjust_scores(w)
    if robust:
        trials = np.load("data/vla/neighbors.npz")["results"]
        for g, h in np.unique(trials[:, :2].astype(int), axis=0):
            pair = trials[(trials[:, :2] == [g, h]).all(1)]
            free = pair[pair[:, 2] == 0, 3].mean()
            occupied = pair[pair[:, 2] == 1, 3].mean()
            w["quality"][2, g + 1, h + 1] -= 10 * (free - min(free, occupied))
    transitions = np.array([[token(t @ r) for t in TRANSFORMS] for r in ALL])
    modes = []
    for c in range(4):
        cost = np.full((24, 4, 6), 100.0)
        for h in range(-1, 2):
            cost[token(np.linalg.matrix_power(Z, -h)), :3, 4 + h] = -w["quality"][
                c, :, h + 1
            ]
        for _ in range(8):
            cost[:, :, :3] = (cost.min(2)[transitions, np.arange(3)] + 1)[:, None, :]
        for k, last in itertools.product(range(24), range(4)):
            modes.append(
                (np.r_[oh(4, c), oh(24, k), oh(4, last)], int(cost[k, last].argmin()))
            )
    fit(m.motor, modes)


def vision(m):
    z = np.load(ROOT / "hand.npz")
    x = torch.from_numpy(z["rgb"]).permute(0, 3, 1, 2).float() / 255
    y = torch.tensor(z["label"][:, :2]).float()
    opt = torch.optim.AdamW([*m.read.parameters(), *m.shift.parameters()], lr=0.003)
    best = 0
    for i in range(400):
        idx = torch.randint(840, (80,))
        z = x[idx]
        pred, shift = m.vision(z)
        loss = F.cross_entropy(pred, y[idx, 0].long()) + F.smooth_l1_loss(
            shift[:, 0], y[idx, 1]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 49:
            with torch.no_grad():
                logits, d = m.vision(x[840:])
                ok = int((logits.argmax(1) == y[840:, 0]).sum())
                error = float((d[:, 0] - y[840:, 1]).abs().median())
                print(i, ok, "/280", error, "mm")
                if ok - error * 10 > best:
                    best = ok - error * 10
                    torch.save(m.state_dict(), "checkpoints/pixel-grasp.pt")
                if ok == 280 and error < 0.4:
                    break
        if i == 199:
            opt.param_groups[0]["lr"] = 0.001


if __name__ == "__main__":
    torch.manual_seed(54658)
    m = Grasp()
    curriculum(m)
    vision(m)
