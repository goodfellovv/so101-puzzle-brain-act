"""Learn the distinction between a completed small move and a dropped window."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.progress import progress_net


def train():
    torch.manual_seed(900442)
    data = np.load("data/vla/progress.npz")
    train = torch.tensor(data["pairs"][data["ids"] < 2]).float()
    test = torch.tensor(data["pairs"][data["ids"] >= 2]).float()
    labels = torch.tensor([0, 1])
    net = progress_net()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.012)
    for _ in range(400):
        idx = torch.randint(len(train), (96,))
        x = train[idx].flatten(0, 1)
        y = labels.repeat(len(idx))
        # A visible but slow manipulation can end with large finger error.
        slow = x[::2].clone()
        slow[:, :6] *= torch.rand(len(slow), 1) * 0.025
        slow[:, 12:14] = torch.rand(len(slow), 2) * 0.7
        slow[:, 14:] = torch.rand(len(slow), 2) * 0.6 + 0.16
        slow[:, 11] = torch.rand(len(slow)) * 0.6
        stationary = torch.rand_like(slow) * 0.001
        stationary[:, 11] = torch.rand(len(slow)) * 0.004
        stationary[:, 12:] = torch.rand(len(slow), 4) * 0.03
        x = torch.cat([x, slow, stationary])
        y = torch.cat([y, torch.zeros(2 * len(slow), dtype=torch.long)])
        x[:, :6] += torch.rand(len(x), 6) * 0.0004
        x[:, 12:] += torch.rand(len(x), 4) * 0.02
        logits = net(x)
        optimizer.zero_grad()
        F.cross_entropy(logits, y).backward()
        optimizer.step()
    with torch.inference_mode():
        pred = net(test).argmax(-1)
        accuracy = (pred == labels).float().mean(0)
        print("held-out actual / dropped", accuracy.tolist(), "windows", len(test))
        if min(accuracy) < 0.95:
            raise RuntimeError("Progress head below threshold")
    return net


if __name__ == "__main__":
    net = train()
    state = torch.load("checkpoints/S07.pt", weights_only=True, mmap=True)
    state["model"].update({"progress." + k: v for k, v in net.state_dict().items()})
    state["place_length"] = 150
    torch.save(state, "checkpoints/S09.pt")
