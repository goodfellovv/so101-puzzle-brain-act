"""Fit the K28 evidence MLP on hard negative proposals without changing its context."""

import torch
from torch.nn import functional as F

from brain_act.kit import load
from training.kit_data import OUT, prepare
from training.kit_reject import CACHE, quality


def reinforce_mistakes(x, y, delta):
    # This operation uses labels in offline training and development stress tests only.
    confidence, _, absolute, quality, _, norm = x.unbind(-1)
    absent = (1 - y).flatten(1)[:, None]
    wrong = absent * (confidence.amax(-1, True) == confidence)
    raw = absolute * 10 + 50 + delta * wrong
    prob = raw.softmax(-1)
    return torch.stack(
        [
            prob,
            (raw - raw.amax(-1, True)) / 10,
            (raw - 50) / 10,
            quality,
            prob * (3 * quality).sigmoid(),
            norm,
        ],
        -1,
    )


@torch.no_grad()
def challenge(head, data, truth):
    chunks = [head.decode(z) for z in data.split(16)]
    p, n = (torch.cat(v) for v in zip(*chunks, strict=True))
    i = torch.arange(len(p))
    j = i % 2
    exact = (((p > 0) == truth.bool()).all(-1) & (n.argmax(-1) == truth.sum(-1)))[i, j]
    extra = ((p[i, j] > 0) & ~truth[i, j].bool()).any(-1)
    return int(exact.sum()), int(extra.sum())


def fit():
    prepare()
    torch.manual_seed(138190)
    net = load(OUT / "k28.pt")
    m = net.brain.inventory
    m.requires_grad_(False)
    m.vote.requires_grad_(True)
    m.presence.requires_grad_(True)
    x, y, v, t, a, b, c, d = torch.load(CACHE, weights_only=True)
    hard = reinforce_mistakes(c, d, 5.0)
    base, extra = challenge(m, hard, d)
    print("before stress", base, extra, flush=True)
    dev = ((v, t), (c, d))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=0.0016)
    best, last = (base - extra, base), 0
    for it in range(1, 601):
        known = torch.randint(len(y), (64,))
        idx = torch.randint(len(b), (48,))
        augment = reinforce_mistakes(a[idx], b[idx], torch.rand(48, 28, 1) * 8)
        out, num = m.decode(torch.cat([x[known], augment]))
        truth = torch.cat([y[known], b[idx]])
        loss = F.binary_cross_entropy_with_logits(
            out, truth, pos_weight=torch.tensor(1.7)
        )
        loss += 0.5 * F.cross_entropy(num.flatten(0, 1), truth.sum(-1).long().flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            correct, fp = challenge(m, hard, d)
            print("step", it, "stress", correct, fp, end=" ")
            devscore, ok = quality(m, *dev)
            score = (correct - fp + devscore[0], correct)
            passed = ok and correct > base and fp <= 6
            if score > best or passed:
                last, best = it, score
                torch.save(m.state_dict(), OUT / "k30-head.pt")
            if passed:
                torch.save(net.state_dict(), OUT / "k30.pt")
                print("gate", True, flush=True)
                return
            if it - last >= 150:
                break
    print("gate", False, flush=True)


if __name__ == "__main__":
    fit()
