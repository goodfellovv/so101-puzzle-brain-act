"""Refit the top-view MLP with a cost for false repairs after a full assembly."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_decisions import measure
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import cache, read


def materialize(brain, items):
    x, y = items
    with torch.no_grad():
        old = torch.cat([brain.board.verify.classify(batch) for batch in x.split(48)])
    return x, y, old.flatten()


def loss(module, samples, synthetic):
    x, y, old = samples
    i = torch.randint(len(y), (128,))
    pred = module.classify(x[i]).flatten()
    weight = torch.tensor(
        [2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        if synthetic
        else [3.8, 1.35, 1.25, 1.15, 1.0]
    )
    good = (y[i] < (1 if synthetic else 2)).float()
    ce = F.binary_cross_entropy_with_logits(pred, good, reduction="none")
    keep = F.smooth_l1_loss(pred, old[i])
    return (ce * weight[y[i]]).mean() + 0.045 * keep


def rates(brain, pair, holdout=False):
    a = measure(brain, pair[0], 681801 if holdout else 916753, False)
    error = 1 - (a[0][0] + a[1][0]) * 0.5
    wrong = [a[2][0], a[3][0]]
    absent = [a[4][0]]
    if not holdout:
        b = measure(brain, pair[1], 916754, True)
        error += 1 - b[0][0]
        wrong.extend([b[1][0], b[2][0]])
        absent.extend(row[0] for row in b[3:])
    return error, wrong, max(absent)


def compare(now, baseline, holdout=False):
    diff = max(x - y for x, y in zip(now[1], baseline[1], strict=True))
    valid = diff <= 0.03 and now[-1] == 0
    passed = valid and now[0] <= (1.0 if holdout else 0.8) * baseline[0]
    return (int(valid), -now[0], -sum(now[1])), passed


def run():
    prepare()
    torch.manual_seed(543508)
    dest = MODELS / "u57.pt"
    if dest.exists():
        raise FileExistsError(dest)
    brain = load(MODELS / "u22.pt").brain
    judge = deepcopy(brain.board.verify.judge)
    records = read(DATA / "u56.pt")
    examples = [materialize(brain, s) for s in records[:2]]
    head = brain.board.verify
    opt = torch.optim.AdamW(head.judge.parameters(), lr=0.00055)
    best = None
    for i in range(401):
        if i % 25 == 0:
            s = rates(brain, records[2:])
            if not i:
                baseline = s
            quality, passed = compare(s, baseline)
            print(i, "miss, early, absent", s, "passed", passed, flush=True)
            if best is None or quality > best:
                best, last = quality, i
                torch.save(head.judge.state_dict(), dest)
            if passed or i >= 400 or i - last >= 125:
                break
        opt.zero_grad()
        objective = loss(head, examples[0], False) + 0.42 * loss(
            head, examples[1], True
        )
        objective.backward()
        torch.nn.utils.clip_grad_norm_(head.judge.parameters(), 1.5)
        opt.step()
    print("chosen", last, checksum(dest), flush=True)
    if not passed:
        print("stopped before independent check")
        return
    with torch.no_grad():
        features = [cache(head, read(DATA / "u21c-holdout.pt"))]
        head.judge = judge
        initial = rates(brain, features, True)
        head.judge.load_state_dict(read(dest))
        final = rates(brain, features, True)
        print(
            "holdout",
            initial,
            final,
            "passed",
            compare(final, initial, True)[1],
            flush=True,
        )


if __name__ == "__main__":
    run()
