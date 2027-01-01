"""Unordered cardinality supervision, using only training labels and neural features."""

from itertools import permutations

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from brain_act.fragment import FragmentReadout
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_consider import cache, measure
from training.unseen_contrast import groups
from training.unseen_grip_data import DATA, MODELS
from training.unseen_similar import DEV, TRAIN, inputs
from training.unseen_similar import measure as validate
from training.unseen_texture import read

ORDERS = torch.tensor(list(permutations(range(4))))


def nll(classes, y):
    # The four detections have no supervised order. Absent entries collapse
    # to the same fifth label. Remove duplicates for exact set likelihood.
    y = y.reshape(-1, 4).bool()
    c = classes.reshape(-1, 4, 5).log_softmax(-1)
    target = torch.where(y, torch.arange(4), 4)
    indices = target[:, ORDERS].transpose(1, 2)
    likelihood = c.gather(2, indices).sum(1).logsumexp(1)
    return ((5 - y.sum(1)).float().lgamma() - likelihood).mean()


def objective(head, pred, classes, y):
    n = head.count(pred.sigmoid().sort(-1).values)
    a = F.binary_cross_entropy_with_logits(pred, y, pos_weight=torch.tensor(1.45))
    b = F.cross_entropy(n.flatten(0, 1), y.sum(-1).long().flatten())
    return a + 0.38 * b + 0.19 * nll(classes, y) + 0.018 * classes.square().mean() / 25


def draw(data, n):
    idx = torch.randint(len(data[1]), (n,))
    return [t[idx] for t in data]


def baseline_weights():
    learned = MODELS / "u20.pt"
    if learned.exists():
        return read(learned)
    return read(MODELS / "u126-package.pt")["core"]["detail"]


def fit():
    prepare()
    torch.manual_seed(854313)
    path = MODELS / "u132.pt"
    if path.exists():
        raise FileExistsError(path)
    head = ContrastHead().eval().requires_grad_(False)
    head.load_state_dict(baseline_weights())
    train, dev = inputs(TRAIN), inputs(DEV)
    baseline = validate(head, None, dev)
    target = [cache(head, d) for d in groups(True, "u20")]

    def batch(f):
        src = read(DATA / f)
        return cache(head, src), src[2]

    difficult = [batch(f"u72-{j}.pt") for j in range(4)]
    ordinary = [cache(head, d) for d in groups(False, "u20")]
    extra = [batch(f"u74-{j}.pt")[0] for j in range(8)]
    ordinary.append(tuple(torch.cat(v) for v in zip(*extra, strict=True)))
    model = FragmentReadout()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    best, last = None, 0
    for i in range(601):
        if i % 25 == 0:
            control = measure(head, model, target, difficult)
            novel = validate(head, model, dev)
            a, b, _, d, e = control
            if i == 0:
                assert (
                    a == 1774 and b == 214 and d == 32 and e == 84 and novel == baseline
                )
            deficits = [
                novel[0] - int(0.90 * baseline[0]),
                novel[1][4] - baseline[1][4],
                novel[2] - baseline[2],
                novel[3] - baseline[3],
                1772 - a,
                214 - b,
                d - 32,
                e - 84,
            ]
            excess = sum(max(x, 0) for x in deficits)
            passed = excess == 0
            key = (excess, novel[0], novel[1][4], novel[2], novel[3], d + e)
            if best is None or key < best:
                torch.save(model.state_dict(), path)
                last, best = i, key
            print(i, control, novel, "best", last, "passed", passed, flush=True)
            if passed or i - last >= 200 or i >= 600:
                break
        if i in (225, 425):
            opt.param_groups[0]["lr"] *= 0.5
        samples = [draw(z, k) for z, k in zip(ordinary, (12, 18, 16, 42), strict=True)]
        x, old, y = (torch.cat(t) for t in zip(*samples, strict=True))
        score, classes = model.estimate(x, old)
        loss = objective(head, score, classes, y)
        x2, old2, y2 = draw(train, 64)
        score2, classes2 = model.estimate(x2, old2)
        loss = loss + 0.65 * objective(
            head, score2[:, 2:], classes2[:, 2:], y2[:, None].float()
        )
        loss = loss + 0.00015 * (
            (score - old).square().mean() + (score2 - old2).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
    print("chosen", last, checksum(path), "passed", passed, flush=True)


if __name__ == "__main__":
    fit()
