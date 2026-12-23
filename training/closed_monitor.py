"""Train paired return recognition, event consistency and aborted-closure recovery."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import ComparisonBrain, MissedGrasp
from brain_act.floating import load
from training.closed_data import DATA, OUT, prepare
from training.neural_core import fit, hot


def paired(m):
    ref, now = (
        torch.tensor(np.load(DATA / "pairs.npy")).permute(1, 0, 4, 2, 3).float() / 255
    )
    y = torch.arange(len(ref)) % 2
    train = 1536
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    for it in range(600):
        i = torch.randint(train, (128,))
        loss = F.cross_entropy(m(now[i], ref[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 25 == 0:
            with torch.no_grad():
                p = m(now[train:], ref[train:]).softmax(1)[:, 0]
                false = int((p[1::2] > 0.5).sum())
                true = int((p[::2] > 0.5).sum())
                print("return", it + 1, "matched", true, "false", false, "of 256 each")
                if not false and true >= 254:
                    return
    raise RuntimeError("paired detection insufficient")


def consistency(m):
    decision, overlap = torch.cartesian_prod(torch.arange(6), torch.arange(2)).T
    # If only the last piece remains there is no different goal to skip to.
    labels = decision.clone()
    labels[(decision == 3) & (overlap == 1)] = 2
    fit(
        m.output,
        torch.cat([hot(decision, 6), overlap[:, None]], 1),
        labels[:, None],
        [6],
        lr=0.035,
    )


def recovery(m):
    # Train near an actual contact, a failed closure, an open approach and
    # a commanded release. Vary jaw velocity and reliability of visual evidence.
    n = 16000
    view = (torch.randn(n, 3) * 5).softmax(1)
    group = torch.randint(5, (n,))
    aperture = torch.rand(n)
    q = aperture * 1.95 - 0.17
    command = torch.where(group < 3, torch.tensor(-0.175), 0.23 + torch.rand(n) * 1.5)
    command[group == 4] = 0.0
    q[group == 0] = torch.rand(int((group == 0).sum())) * 0.28 - 0.16
    q[group == 1] = torch.rand(int((group == 1).sum())) * 0.17 + 0.235
    q[group == 2] = torch.rand(int((group == 2).sum())) * 0.21 + 0.10
    prior = q + torch.randn(n) * 0.14
    evidence = (q < 0.105) | ((view[:, 0] > 0.4) & (q < 0.193))
    abort = (group < 3) & evidence
    x = torch.cat([q[:, None], prior[:, None], command[:, None], view], 1)
    scale = torch.tensor([12.0, 0.1, 10.0, 2.0, 1.0, 1.0])
    x = x * scale
    opt = torch.optim.AdamW(m.confidence.parameters(), lr=0.009)
    for it in range(1200):
        i = torch.randint(n - 2000, (384,))
        loss = F.cross_entropy(m.confidence(x[i]), abort[i].long())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 50 == 0:
            with torch.no_grad():
                choice = m.confidence(x).argmax(1)
                rate = float((choice[-2000:] == abort[-2000:]).float().mean())
                false = int(choice[group == 1].sum())
                if (it + 1) % 200 == 0 or (not false and rate > 0.990):
                    print(
                        "missed object",
                        it + 1,
                        rate,
                        "incorrect returns on holds",
                        false,
                    )
                if not false and rate > 0.990:
                    break
    assert rate > 0.99 and not false
    with torch.no_grad():
        m.confidence[0].weight.mul_(scale)
    a, refresh, lost = torch.cartesian_prod(
        torch.arange(10), torch.arange(2), torch.arange(2)
    ).T
    y = torch.stack([torch.where(lost.bool(), 8, a), torch.maximum(refresh, lost)], 1)
    fit(
        m.revision,
        torch.cat([hot(a, 10), refresh[:, None], lost[:, None]], 1),
        y,
        [10, 2],
        lr=0.2,
    )


def train():
    prepare()
    net = load(OUT / "recurrent.pt")
    brain = ComparisonBrain()
    brain.load_state_dict(
        {k: v for k, v in net.brain.state_dict().items() if not k.startswith("idle.")},
        strict=False,
    )
    paired(brain.idle)
    consistency(brain.event)
    torch.save(brain.state_dict(), OUT / "paired.pt")
    net.brain = brain
    net.act.observer = MissedGrasp()
    recovery(net.act.observer)
    torch.save(net.act.state_dict(), OUT / "monitor.pt")
    torch.save(net.state_dict(), OUT / "compare.pt")


if __name__ == "__main__":
    train()
