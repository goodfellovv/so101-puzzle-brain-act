"""Refine the visual identity scores without labels from acceptance episodes."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import load
from training.closed_data import DATA, OUT, prepare
from training.neural_priority import SITES


def dataset():
    rows = [
        torch.load(
            DATA / f"crops-{k}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        for k in (0, 1)
    ]
    x = tuple(torch.cat(u) for u in zip(*rows, strict=True))
    ids = x[0].argsort()
    assert torch.equal(x[0][ids], torch.arange(2048))
    return tuple(v[ids] for v in x)


def scores(logit):
    return logit.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)


def decode(logits, features, sites):
    joint = features[:, :, 0, None] + 3 * scores(logits)
    return (joint.transpose(1, 2) * 8).softmax(-1) @ sites


def metrics(err, valid):
    x = err[valid].numpy()
    median, p95 = np.percentile(x, [50, 95])
    count = int((x > 10).sum())
    print(
        "misses",
        count,
        "of",
        len(x),
        "median/p95 mm",
        np.round([median, p95], 3),
        flush=True,
    )
    return count, median, p95


def improved(before, after):
    return (
        after[0] * 3 <= before[0] * 2
        and after[1] < before[1] + 0.15
        and after[2] <= 2.5
    )


def train():
    prepare()
    net = load(OUT / "reliable.pt")
    m = net.act.attention.identify
    _, crops, ix, h, p, valid, original, nearest = dataset()
    xy = SITES[ix] + h[:, :, 1:3] * 0.008
    dist = torch.cdist(p, xy, compute_mode="donot_use_mm_for_euclid_dist") * 1000
    boundary = 1536
    train_ids = torch.arange(boundary)
    test_ids = torch.arange(boundary, len(ix))
    hard = train_ids[((original[:boundary] > 10) & valid[:boundary]).any(1)]
    pool = torch.cat([train_ids, hard.repeat(5)])
    print(
        "training cases",
        boundary,
        "difficult",
        len(hard),
        "no proposal",
        int(((nearest > 10) & valid).sum()),
        flush=True,
    )

    def rgb(t):
        return (crops[t].float() / 255 - 0.55) * 3

    with torch.no_grad():
        teacher = torch.cat([m(rgb(j)) for j in torch.arange(len(crops)).split(32)])
        print("before full precision", flush=True)
        metrics(original[test_ids], valid[test_ids])

    @torch.no_grad()
    def observe():
        pred = torch.cat([decode(m(rgb(j)), h[j], xy[j]) for j in test_ids.split(32)])
        e = torch.linalg.norm(pred - p[test_ids], dim=-1) * 1000
        return metrics(e, valid[test_ids])

    print("before compact crops", flush=True)
    before = observe()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00022, weight_decay=0.005)
    best = before[0]
    last = 0
    for it in range(1, 1501):
        ids = pool[torch.randint(len(pool), (10,))]
        z = rgb(ids)
        logits = m(z + torch.randn_like(z) * 0.006)
        score = scores(logits)
        proposal = h[ids, :, 0]
        gap = dist[ids]
        d, k = gap.min(1)
        mark = d < 5.0
        local = F.nll_loss(score[mark], k[mark])
        joint = (proposal[:, None, :] + 3 * score.transpose(1, 2)) * 3
        target = gap < 4.2
        ok = target.any(2) & valid[ids]
        loss1 = (
            joint.logsumexp(2) - joint.masked_fill(~target, -10000.0).logsumexp(2)
        )[ok].mean()
        # Retain readiness of the face forecaster when the object was recognised.
        prev = teacher[ids][mark]
        loss2 = F.kl_div(
            logits[mark].log_softmax(-1), prev.softmax(-1), reduction="batchmean"
        )
        loss = loss1 + 0.4 * local + 0.12 * loss2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it % 50 == 0:
            print("step", it, end=" ", flush=True)
            after = observe()
            if after[0] < best:
                last = it
                best = after[0]
                weights = deepcopy(m.state_dict())
                torch.save(weights, OUT / "identity.pt")
            if improved(before, after):
                torch.save(net.state_dict(), OUT / "focus.pt")
                print("qualified for uncompressed visual check")
                return
            if it - last >= 250:
                print("stop. five comparisons without improvement")
                return


if __name__ == "__main__":
    train()
