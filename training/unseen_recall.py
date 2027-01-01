"""Inventory learning on nearly interchangeable parts with mixed annotation coverage."""

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from brain_act.membership import Membership
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_consider import cache, measure
from training.unseen_contrast import groups
from training.unseen_grip_data import DATA, MODELS
from training.unseen_similar import DEV, TRAIN, inputs
from training.unseen_similar import measure as validate
from training.unseen_texture import read


def curriculum(data, n):
    x, b, y = data
    labels = b[:, 2] > 0
    exact = (labels == y).all(1)
    missed = (y & ~labels).any(1)

    def draw(ids, k):
        group = torch.where(ids)[0]
        return group[torch.randint(len(group), (k,))]

    batch = torch.cat(
        [draw(exact, n), draw(missed, n), torch.randint(len(y), (2 * n,))]
    )
    return x[batch], b[batch], y[batch].float()


def objective(head, score, count, truth):
    size = head.count(score.sigmoid().sort(-1).values)
    number = truth.sum(-1).long()
    loss = F.binary_cross_entropy_with_logits(
        score, truth, pos_weight=torch.tensor(2.4)
    )
    return loss + 0.32 * F.cross_entropy(size, number) + F.cross_entropy(count, number)


def fit():
    prepare()
    torch.manual_seed(695991)
    out = MODELS / "u128.pt"
    if out.exists():
        raise FileExistsError(out)
    head = ContrastHead().eval().requires_grad_(False)
    head.load_state_dict(read(MODELS / "u20.pt"))
    train, dev = inputs(TRAIN), inputs(DEV)
    failures = validate(head, None, train)
    if failures[0] < 50 or failures[1][4] < 10:
        raise ValueError(f"Too few difficult scenes {failures}")
    baseline = validate(head, None, dev)
    print("error counts, 0 to 4, extra full, missing", baseline, flush=True)
    target = [cache(head, d) for d in groups(True, "u20")]

    def batch(f):
        src = read(DATA / f)
        return cache(head, src), src[2]

    difficult = [batch(f"u72-{j}.pt") for j in range(4)]
    ordinary = [cache(head, d) for d in groups(False, "u20")]
    extra = [batch(f"u74-{j}.pt")[0] for j in range(8)]
    ordinary.append(tuple(torch.cat(v) for v in zip(*extra, strict=True)))
    model = Membership()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best, last = None, 0
    for i in range(501):
        if i % 25 == 0:
            control = measure(head, model, target, difficult)
            novel = validate(head, model, dev)
            a, b, _, d, e = control
            if i == 0:
                assert (
                    a == 1774 and b == 214 and d == 32 and e == 84 and novel == baseline
                )
            held = a >= 1772 and b >= 214 and d <= 32 and e <= 84
            safe = (
                novel[1][4] <= baseline[1][4]
                and novel[2] <= baseline[2]
                and novel[3] <= baseline[3]
            )
            passed = held and safe and novel[0] <= 0.90 * baseline[0]
            key = (
                int(passed),
                int(held and safe),
                -novel[0],
                -novel[1][4],
                -novel[2],
                -novel[3],
            )
            if best is None or key > best:
                torch.save(model.state_dict(), out)
                last, best = i, key
            print(i, control, novel, "best", last, "passed", passed, flush=True)
            if passed or i - last >= 200 or i >= 500:
                break
        if i in (175, 350):
            opt.param_groups[0]["lr"] *= 0.5
        samples = []
        for data, n in zip(ordinary, (10, 18, 18, 34), strict=True):
            ids = torch.randint(len(data[1]), (n,))
            samples.append([t[ids] for t in data])
        x, old, y = (torch.cat(t) for t in zip(*samples, strict=True))
        score, count = model.estimate(x, old)
        loss = objective(
            head, score.flatten(0, 1), count.flatten(0, 1), y.flatten(0, 1)
        )
        x2, old2, y2 = curriculum(train, 16)
        score2, count2 = model.estimate(x2, old2)
        loss = loss + 0.52 * objective(head, score2[:, 2], count2[:, 2], y2)
        loss = loss + 0.00015 * (
            (score - old).square().mean() + (score2 - old2).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
    print("chosen", last, checksum(out), "passed", passed, flush=True)


if __name__ == "__main__":
    fit()
