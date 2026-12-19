"""Relearn intermediate goal selection after the first validated placement."""

import torch
from torch.nn import functional as F

from brain_act.neural import load, mlp
from training.neural_order import check, targets
from training.neural_partial import check as partial_check
from training.neural_readout import C


def labels(v, done, skip):
    first, park = targets(v, done, skip)
    park[done.any(1)] = 4
    return first, park


def train(brain):
    old = brain.temporary.request
    m = mlp(12, 96, 5)
    opt = torch.optim.AdamW(m.parameters(), lr=0.01)
    for it in range(1900):
        v = torch.rand(512, 4)
        v[:256] = ((v[:256] - 0.65) * 20).sigmoid()
        done = torch.rand_like(v) < 0.42
        skip = torch.rand_like(v) < 0.18
        skip[:220] = False
        done[:300] = False
        _, park = labels(v, done, skip)
        x = torch.cat(
            [v, done.float() * 0.86 + torch.rand_like(v) * 0.14, skip.float()], 1
        )
        with torch.no_grad():
            teacher = old(x[:300]).softmax(-1)
        logits = m(x)
        penalty = F.softplus(logits[:, :4] - logits[:, 4:] + 8) * (done | skip)
        loss = F.cross_entropy(logits, park) + penalty.mean()
        loss = loss + 2 * F.cross_entropy(logits[:300], teacher)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == 1400:
            opt.param_groups[0]["lr"] *= 0.2
    brain.temporary.request = m


if __name__ == "__main__":
    torch.manual_seed(385128)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "candidate46.pt")
    train(net.brain)
    if check(net.brain, labels) and partial_check(net)[1] == 0:
        torch.save(net.state_dict(), C + "protected.pt")
