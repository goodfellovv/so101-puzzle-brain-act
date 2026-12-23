"""Sensor curriculum augmented with visited states missed in the first roll-out."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import SensorACT
from training.closed_data import DATA, OUT, prepare


def visited(net):
    filename = DATA / "feedback.npy"
    if not filename.exists():
        records = []
        for path in sorted(Path("outputs/closed/motor-pick-403271").glob("*.npy")):
            z = torch.from_numpy(np.load(path)).float()
            q, p, target = z[1:, :6], z[:-1, :6], z[:-1, 14:20]
            ids = z[:-1, 13].long()
            tag = net.servo.tags.weight[0, ids].detach()
            records.append(
                torch.stack(
                    [
                        tag,
                        (q - target).abs()[:, :5].amax(1),
                        (q - p).abs()[:, :5].amax(1),
                        (q - p).abs()[:, 5],
                        q[:, 5],
                        target[:, 5],
                    ],
                    1,
                )
            )
        np.save(filename, torch.cat(records).numpy())
    return torch.from_numpy(np.load(filename))


def train():
    prepare()
    w = torch.load(OUT / "motor.pt", weights_only=True)
    net = SensorACT(
        w["servo.next.weight"].shape[0], w["decoder.factor.weight"].shape[0]
    )
    net.load_state_dict(
        {k: v for k, v in w.items() if not k.startswith("servo.observe.")}, strict=False
    )
    layer = net.servo
    with torch.no_grad():
        layer.scales.weight.copy_(
            torch.diag(torch.tensor([1.5, 300, 1500, 440, 0.04, 0.04])).repeat(2, 1)
        )
        layer.scales.weight[7, 1] = 8
        layer.scales.bias.zero_()
        layer.scales.requires_grad_(False)
    actual = visited(net)
    x = torch.rand(40000, 6)
    x[:, 0] = torch.randint(2, (len(x),)).float()
    calm = torch.rand(len(x), 1) < 0.43
    small = (torch.rand(len(x), 3) < 0.60) | calm
    x[:, 1:4] = torch.where(
        small,
        x[:, 1:4] * torch.tensor([0.0031, 0.00048, 0.0019]),
        torch.tensor([0.004, 0.00065, 0.0025])
        + x[:, 1:4] ** 2 * torch.tensor([0.21, 0.17, 0.98]),
    )
    fast = x[:, 0] == 0
    x[fast, 1] = torch.rand(int(fast.sum())) * 0.24
    x[:, 4:] = x[:, 4:] * 1.95 - 0.17
    x = torch.cat([x, actual.repeat(4, 1)], 0)
    y = torch.where(
        x[:, 0].bool(),
        (x[:, 1] < 0.0035) & (x[:, 2] < 0.00055) & (x[:, 3] < 0.0022),
        x[:, 1] < 0.115,
    ).long()
    opt = torch.optim.AdamW(layer.parameters(), lr=0.004)
    for it in range(1000):
        i = torch.randint(4000, len(x), (256,))
        loss = F.cross_entropy(layer.motion(x[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 50 == 0:
            with torch.no_grad():
                hit = (
                    (layer.motion(x[:4000]).argmax(1) == y[:4000]).float().mean().item()
                )
                missed = (
                    (layer.motion(actual).argmax(1) != y[-len(actual) :]).sum().item()
                )
                print(it + 1, "holdout", hit, "misses visited", missed)
                if hit > 0.995 and not missed:
                    torch.save(net.state_dict(), OUT / "feedback.pt")
                    return
    raise RuntimeError("unreliable motion feedback")


if __name__ == "__main__":
    train()
