"""Recalibrate the same shared inventory head for twelve fragment types."""


import torch
from torch.nn import functional as F

from brain_act.kit import load
from library_scene import ROOT
from training.kit_data import OUT, dataset, prepare
from training.kit_reject import CACHE
from training.trio_transfer import availability, evidence


def bank(brain, key):
    x, y = dataset(key)
    path = ROOT / ("scores-k36-" + key + ".pt")
    if not path.exists():
        torch.save(evidence(brain, x[:, 0], y), path)
    result = torch.load(path, weights_only=True)
    print("evidence", key, len(x), flush=True)
    return result


@torch.no_grad()
def score(head, dev):
    a, (full, n) = availability(head, dev[0])
    b, (prev, m) = availability(head, dev[1])
    assert n == 64 and m == 102
    excess = (
        sum(max(0, 246 - v) for v in a)
        + 2 * max(0, 62 - full)
        + max(0, 497 - sum(b[:2]))
        + 2 * max(0, 101 - prev)
    )
    print("trio", a, full, "original", b, prev, "excess", excess, flush=True)
    return excess, -sum(a + b) - full - prev


def objective(head, data, n):
    x, y = data
    idx = torch.randint(len(x), (n,))
    z, t = x[idx], y[idx]
    logit, count = head.decode(z)
    loss = F.binary_cross_entropy_with_logits(logit, t, pos_weight=torch.tensor(1.7))
    return loss + 0.5 * F.cross_entropy(count.flatten(0, 1), t.sum(-1).long().flatten())


def main():
    prepare()
    torch.manual_seed(839170)
    net = load(OUT / "k36.pt")
    b = net.brain
    head = b.inventory
    dev = (bank(b, "trio-dev"), bank(b, "dev"))
    best = score(head, dev)
    last = 0
    known = bank(b, "trio-train"), bank(b, "train")
    unseen = torch.load(CACHE, weights_only=True)[4:6]
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    for it in range(1, 701):
        loss = objective(head, known[0], 56)
        loss += 0.74 * objective(head, known[1], 40)
        loss += 0.22 * objective(head, unseen, 24)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            print("step", it, end=" ", flush=True)
            now = score(head, dev)
            if now < best:
                best, last = now, it
                torch.save(head.state_dict(), OUT / "k39-inventory.pt")
            if best[0] == 0 or it - last >= 175:
                break
    print("best", last, best, "gate", best[0] == 0, flush=True)


if __name__ == "__main__":
    main()
