"""Predict the outcome of an approach from wrist features and distil a grasp choice."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Controller, hard
from training.neural_core import fit, hot
from training.neural_effort import counts
from training.neural_readout import C
from training.pixel_data import ROOT
from training.train_brain import ALL, BASES, token


def train(m):
    # A continuous range of labelled approaches to all 24 orientations.
    opt = torch.optim.AdamW(m.forecast.parameters(), lr=0.009)
    for it in range(1400):
        k = torch.randint(24, (512,))
        a = k % 4 + (torch.rand(512) - 0.5)
        direction = torch.rand(512) * 2 - 1
        turns = (a - direction).round()
        view = torch.cat(
            [
                hot(k, 24),
                (direction * torch.pi / 2)[:, None],
                ((a - direction - turns) * 2)[:, None],
            ],
            1,
        )
        true = k // 4 * 4 + turns.long() % 4
        opt.zero_grad()
        loss = F.cross_entropy(m.forecast(view), true)
        loss.backward()
        opt.step()
        if it % 200 == 199:
            with torch.no_grad():
                hit = int((m.forecast(view).argmax(1) == true).sum())
            print("forecast", it + 1, hit, flush=True)
            if hit >= 508:
                break
    cost, shift = map(torch.tensor, counts())
    b = (torch.arange(160) + 0.5) / 80 - 1
    fit(m.direction, b[:, None], (b >= 0).long()[:, None], [2], lr=0.15)
    c, k, j, s = torch.cartesian_prod(
        torch.arange(4), torch.arange(24), torch.arange(2), torch.arange(2)
    ).T
    shorter = cost[c, shift[j, k]] < cost[c, k]
    target = (s.bool() ^ shorter).long()
    x = torch.cat([hot(k, 24), hot(c, 4), hot(j, 2), hot(s, 2)], 1)
    fit(m.effort, x, target[:, None], [2], steps=1800, lr=0.018)


@torch.no_grad()
def measure(m):
    raw = np.load(ROOT / "wrist.npy", mmap_mode="c")[-64:]
    labels = np.load(ROOT / "labels.npy")[-64:]
    rows = []
    for i in range(0, len(raw), 8):
        batch = torch.from_numpy(raw[i : i + 8]).permute(0, 1, 4, 2, 3).float() / 255
        enc = m.attention(batch)
        cols = []
        for goal in torch.eye(4):
            obj = goal.expand(len(batch), -1)
            _, latent, _ = m.readout(*enc[:3], obj)
            pred = m.strategy.predict(obj, enc[0], enc[3], latent)
            cols.append(torch.cat([pred, latent], -1))
        rows.append(torch.stack(cols, 1))
    z = torch.cat(rows).flatten(0, 1)
    p = labels[:, :, :2].reshape(-1, 2) * 0.002 + [0.02 - 0.0388353, -0.16]
    a = labels[:, :, 3].flatten()
    turns = np.rint((a - np.arctan2(p[:, 1], p[:, 0])) * 2 / np.pi).astype(int)
    valid = np.linalg.norm(p, axis=1) > 0.146
    true = torch.tensor(labels[:, :, 2].astype(int).flatten() * 4 + turns % 4)
    correct = (z[:, :24].argmax(1) == true)[valid].float().mean()
    print("prediction", float(correct), "eligible", int(valid.sum()), flush=True)
    cost, shift = map(torch.tensor, counts())
    mapping = torch.tensor([[token(v @ u) for u in BASES] for v in ALL])
    original = []
    actual = []
    for i in range(6):
        cell = torch.eye(4).repeat(64, 1)
        face = torch.eye(6)[i].expand(len(z), -1)
        rel = hard(m.contact.intent(torch.cat([face, z[:, :24]], 1)))
        x = torch.cat(
            [
                rel,
                cell,
                hard(m.strategy.direction(z[:, -1:])),
                torch.eye(2)[0].expand(len(z), -1),
            ],
            1,
        )
        choice = m.strategy.effort(x).argmax(-1)
        gt = mapping[true, i]
        alt = shift[(z[:, -1] >= 0).long(), gt]
        original.extend(cost[cell.argmax(1), gt][valid].tolist())
        actual.extend(
            cost[cell.argmax(1), torch.where(choice.bool(), alt, gt)][valid].tolist()
        )
    print(
        "original",
        np.mean(original),
        "selected",
        np.mean(actual),
        "saved",
        np.mean(original) - np.mean(actual),
        flush=True,
    )
    return float(correct) >= 0.85 and np.mean(original) - np.mean(actual) >= 0.2


if __name__ == "__main__":
    torch.manual_seed(374848)
    torch.backends.nnpack.set_flags(False)
    net = Controller()
    name = "variety.pt" if Path(C + "variety.pt").exists() else "strategy.pt"
    print("training from", name)
    delta = net.load_state_dict(torch.load(C + name, weights_only=True), strict=False)
    assert not delta.unexpected_keys and all(
        k.startswith(
            ("act.strategy.forecast", "act.strategy.effort", "act.strategy.direction")
        )
        for k in delta.missing_keys
    )
    train(net.act.strategy)
    if measure(net.act):
        torch.save(net.state_dict(), C + "forecast.pt")
