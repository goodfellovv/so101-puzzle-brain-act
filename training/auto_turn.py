"""Learn an observed-state controller from regrasp demonstrations, not their timing."""

import time

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.autonomous import TurnACT, load_grasp
from training.auto_reference import OUT, setup


def source():
    d = np.load("data/hierarchy/motor1.npz")
    labels = d["goal"]
    # Pair each recorded turnaround with the corresponding visual grasp embedding.
    rows = [
        np.flatnonzero((labels == [g, a]).all(1))[0]
        for g in (2, 1, 0, 16, 17, 18)
        for a in range(3)
    ]
    y = d["y"][rows]
    return torch.tensor(d["x"]).float(), torch.tensor(y)


def simplify(y, err):
    """Adaptive subdivision of a multi-demonstration curve in action space."""
    z = y[:, :, :, :5].permute(2, 0, 1, 3).flatten(1).double()
    jaw = y[:, :, :, 5].mean((0, 1))
    breaks = torch.where(jaw.diff().abs() > 0.3)[0].tolist()

    def split(a, b):
        if b <= a + 1:
            return [b]
        seg = z[b] - z[a]
        x = z[a + 1 : b] - z[a]
        residual = (
            x
            - (x @ seg / seg.square().sum().clamp_min(1e-10)).clamp(0, 1)[:, None] * seg
        )
        worst = residual.reshape(len(x), -1, 5).square().sum(-1).mean(-1).sqrt()
        if worst.max() <= err:
            return [b]
        pivot = a + 1 + int(worst.argmax())
        return split(a, pivot) + split(pivot, b)

    ids = []
    prev = 0
    for end in breaks + [len(z) - 1]:
        ids += split(prev, end)
        if end in breaks:
            ids.append(end + 1)
        prev = end + 1
    return ids


def train_track(m, fingers):
    model = m.track
    n = len(fingers)
    with torch.no_grad():
        model.finger.weight.copy_(fingers[None])
        model.observe.weight.copy_(
            torch.diag(torch.tensor([340.0, 48.0, 2300.0, 220.0])).repeat(4, 1)
        )
        model.observe.bias.zero_()
        model.observe.requires_grad_(False)
        model.finger.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)
    for it in range(1750):
        batch = 512
        j = torch.randint(n + 1, (batch,))
        j[:20] = n
        src = torch.eye(n + 1)[j, :n]
        idx = j.clamp_max(n - 1)
        gate = torch.rand(batch, 4) < 0.83
        eps = torch.where(
            gate, torch.rand(batch, 4), 2 + torch.rand(batch, 4) ** 3 * 500
        )
        e = eps * torch.tensor([0.002, 0.016, 0.00034, 0.0035])
        offset = e[:, [0, 0, 0, 0, 0, 1]]
        delta = e[:, [2, 2, 2, 2, 2, 3]]
        target = torch.zeros(batch, 6)
        q = torch.cat([target[:, :5], fingers[idx, None]], 1) + offset
        q[j == n] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.299])
        delta[j == n] = 0
        reached = gate.all(-1) & (j != n)
        dest = torch.where(j == n, 0, idx + reached.long()).clamp_max(n - 1)
        a, b = model(src, target, q, q - delta)
        stop = reached & (idx == n - 1)
        loss = F.cross_entropy(a, dest) + F.binary_cross_entropy_with_logits(
            b[:, 2], stop.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        model.align[-1].weight.mul_(6)
        model.align[-1].bias.mul_(6)
        print(
            "training transitions",
            (a.argmax(1) != dest).sum().item(),
            "stop",
            ((b[:, 2] > 0) != stop).sum().item(),
            flush=True,
        )


def train_speed(head, scales):
    opt = torch.optim.AdamW(head.parameters(), lr=0.024)
    for it in range(1200):
        j = torch.randint(len(scales), (384,))
        dist = torch.rand(len(j), 1) ** 3 * 3
        target = torch.minimum(scales[j, None] / dist, torch.ones_like(dist))
        y = torch.cat((target, torch.ones_like(dist)), 1)
        p = head(torch.cat([torch.eye(len(scales))[j], dist], 1))
        loss = F.mse_loss(p, torch.logit(y, eps=0.01))
        opt.zero_grad()
        loss.backward()
        opt.step()


def train():
    setup()
    begin = time.monotonic()
    roll, y = source()
    ids = simplify(y, 0.028)
    print("motion tokens", ids, flush=True)
    model = TurnACT(len(ids))
    base = load_grasp(OUT / "u06.pt")
    with torch.no_grad():
        model.adapt.load_state_dict(base.adapt.state_dict())
        model.wrist.load_state_dict(base.wrist.state_dict())
        model.motor.commands.load_state_dict(base.motor.commands.state_dict())
        model.motor.appearance.load_state_dict(base.motor.appearance.state_dict())
        model.encode.load_state_dict(base.poses.encode.state_dict())
        features = model.features(F.pad(roll, (4, 1))).double()
        z = y[:, :, ids].flatten(2).double()
        weights = torch.linalg.pinv(features, rtol=2e-5) @ z
        print("fit max", float((features @ weights - z).abs().max()), flush=True)
        model.poses.weight.copy_(weights.permute(2, 0, 1))
        jaw = y[:, :, ids, 5].mean((0, 1))
        fingers = torch.where(jaw < 0, 0.299, jaw)
        scales = []
        for a, b in zip([0] + ids, ids):
            speeds = y[:, :, a : b + 1, :5].diff(dim=2).abs().amax(-1)
            scales.append(speeds.quantile(0.88))
        scales = torch.stack(scales).clamp(0.004, 0.072)
        print("observed speed scales", scales.numpy().round(4), flush=True)
    train_track(model, fingers)
    train_speed(model.motor.speed, scales)
    torch.save(model.state_dict(), OUT / "u09.pt")
    print("training s", round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    train()
