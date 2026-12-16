"""Re-label release alternatives using training-only physical counterfactuals."""

import numpy as np
import torch
from torch import nn

from brain_act.reasoning import categorical
from training.executive import teach
from training.reasoning import cross
from training.train_brain import ALL, TRANSFORMS, Z, adjust_scores, token


def targets():
    w = adjust_scores(dict(np.load("checkpoints/P06.npz")))
    risk = np.zeros_like(w["quality"])
    trials = np.load("data/vla/neighbors.npz")["results"]
    for g, h in np.unique(trials[:, :2].astype(int), axis=0):
        pair = trials[(trials[:, :2] == [g, h]).all(1)]
        risk[2, g + 1, h + 1] = max(
            0, pair[pair[:, 2] == 0, 3].mean() - pair[pair[:, 2] == 1, 3].mean()
        )
    nxt = np.array([[token(t @ r) for t in TRANSFORMS] for r in ALL])
    labels = []
    for occupied in (False, True):
        for cell in range(4):
            quality = w["quality"][cell] - 10 * risk[cell] * occupied
            costs = np.full((24, 4, 6), 100.0)
            for h in range(-1, 2):
                k = token(np.linalg.matrix_power(Z, -h))
                costs[k, :3, 4 + h] = -quality[:, h + 1]
            for _ in range(8):
                v = costs.min(2)
                costs[:, :, :3] = (v[nxt, np.arange(3)] + 1.0)[:, None, :]
            labels.append(costs.argmin(2))
    t = torch.tensor(np.stack(labels).reshape(2, 4, 24, 4))
    old = torch.tensor(np.load("data/vla/reasoning.npz")["action"])
    assert torch.equal(t[0].flatten(), old)
    print("different choices with neighbor", int((t[0] != t[1]).sum()))
    return t


def main():
    torch.manual_seed(91214)
    flags, c, s, g = cross(16, 4, 24, 4)
    seen = flags[:, None] >> torch.arange(4) & 1
    x = torch.cat([categorical((c, 4), (s, 24), (g, 4)), seen.float()], 1)
    y = targets()[seen[:, 3], c, s, g]
    motor = nn.Sequential(nn.Linear(36, 128), nn.GELU(), nn.Linear(128, 6))
    original = torch.load("checkpoints/C02.pt", weights_only=True)
    with torch.no_grad():
        motor[0].weight[:, :32].copy_(original["motor.0.weight"])
        motor[0].weight[:, 32:].zero_()
        motor[0].bias.copy_(original["motor.0.bias"])
        motor[2].weight.copy_(original["motor.2.weight"])
        motor[2].bias.copy_(original["motor.2.bias"])
    teach(motor, [x], y, 0.009, "context")
    torch.save(motor.state_dict(), "checkpoints/C07.pt")
    np.savez_compressed("data/vla/context.npz", input=x.numpy(), action=y.numpy())


if __name__ == "__main__":
    main()
