"""Refit the visual evidence fusion with examples of misclassified withdrawals."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import load_motor
from training.closed_data import DATA, OUT, prepare
from training.closed_value import train


def revise():
    prepare()
    net = load_motor(OUT / "feedback.pt")
    logits = net.decoder.appearance
    if (DATA / "withdraw.npy").exists():
        return fit(net, logits)
    z = np.load("outputs/closed/feedback-drop-882411/10.npy")
    missed = (abs(z[:, 11] - 0.85) < 0.00001) & (abs(z[:, 19] - 0.32) < 0.0001)
    # Save the observations needed for reproduction. Empty-hand visual
    # responses are sampled across the confidence interval including saturation.
    np.save(DATA / "withdraw.npy", z[missed, 5])
    fit(net, logits)


def fit(net, logits):
    recorded = torch.from_numpy(np.load(DATA / "withdraw.npy")).float()
    print("withdrawal errors", len(recorded))
    images = (torch.randn(10000, 3) * 4).softmax(1)
    opening = torch.rand(10000) * 1.95 - 0.17
    # Include extreme counterexamples on both sides, including successful
    # grasps labelled empty by vision, and empty closures with a dark object.
    opening[:2500] = torch.rand(2500) * 0.08 + 0.255
    opening[2500:5000] = torch.rand(2500) * 0.22 - 0.16
    opening[5000:6000] = recorded[torch.randint(len(recorded), (1000,))]
    images[:1000] = torch.tensor([1.0, 0.0, 0.0])
    images[5000:6000] = torch.tensor([1.0, 0.0, 0.0])
    x = torch.cat([images, opening[:, None]], 1)
    labels = ((images[:, 0] > 0.46) & (opening < 0.136)).long()
    opt = torch.optim.AdamW(logits.parameters(), lr=0.45, weight_decay=0.003)
    for it in range(500):
        p = logits(x)
        opt.zero_grad()
        F.cross_entropy(p, labels).backward()
        opt.step()
        if (it + 1) % 50 == 0:
            with torch.no_grad():
                hit = int((logits(x).argmax(1) == labels).sum())
                false = int((logits(x[:1000]).argmax(1) == 1).sum())
                if not false and hit >= 9720:
                    print(it + 1, "correct", hit, "false stops", false)
                    break
    with torch.no_grad():
        logits.weight.mul_(6)
        logits.bias.mul_(6)
    train(np.load(DATA / "order.npy"))
    values, chooser = torch.load(OUT / "revised.pt", weights_only=True)
    net.policy.load_state_dict(values)
    net.strategy.effort.load_state_dict(chooser)
    torch.save(net.state_dict(), OUT / "recovery.pt")


if __name__ == "__main__":
    revise()
