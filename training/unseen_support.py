"""Conservative retrieval confidence and separate whole-set evidence in the wrist view."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.availability import AnyVisible, Visibility
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_compare import load
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from training.unseen_visibility import metric


@torch.no_grad()
def whole_set(net, tests, normal):
    def pred(x):
        return torch.cat([net(part)[:, 0].argmax(-1) for part in x.split(64)]).bool()

    x, y, gone = tests
    result = pred(x)
    cost = 0
    values = []
    for group in (~gone, gone):
        a, b = y[group].any(1), result[group]
        false = int((a & ~b).sum())
        full = int((y[group].all(1) & ~b).sum())
        reject = int((~a & ~b).sum())
        n = int(a.sum())
        m = int((~a).sum())
        cost += 2 * max(false - 1, 0) + 5 * full + max(0, m - m // 10 - reject)
        values.append([false, n, reject, m, full])
    for features, _ in normal:
        bad = int((~pred(features)).sum())
        cost += bad
        values.append([bad, len(features)])
    return cost, values


def ranking(value, y):
    # Drive correct retrieval of challenging positives even at a high rejection cost.
    score = value[..., 1] - value[..., 0]
    pairs = score[:, None, :] - score[:, :, None]
    mask = y[:, :, None] & ~y[:, None, :]
    separation = F.softplus(1.7 + pairs[mask]).mean()
    asym = F.binary_cross_entropy_with_logits(
        score, y.float(), pos_weight=torch.tensor(22.0)
    )
    return asym + 0.78 * separation


def fit(any_match):
    prepare()
    torch.manual_seed(755921 if any_match else 162342)
    path = MODELS / ("u134c.pt" if any_match else "u134b.pt")
    if path.exists():
        raise FileExistsError(path)
    x, y, _ = read(DATA / "u133-fit.pt")
    tests = read(DATA / "u133-dev.pt")
    extra, *_ = load("u108train")
    normal = []
    for key in ("u80", "u108", "u112"):
        raw, _, _, free = load(key)
        normal.append((raw, free))
    net = AnyVisible() if any_match else Visibility()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    last, best = 0, None
    for i in range(1, 751 if any_match else 801):
        ids = torch.randint(len(y), (72,))
        more = torch.randint(len(extra), (18,))
        features = torch.cat([x[ids], extra[more]])
        target = torch.cat([y[ids].bool(), torch.ones(len(more), 4, dtype=torch.bool)])
        logits = net(features)
        if any_match:
            truth = target.any(1)
            loss = F.cross_entropy(
                logits[:, 0], truth.long(), weight=torch.tensor([1.0, 2.8])
            )
        else:
            loss = ranking(logits, target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if i in (275, 525):
            opt.param_groups[0]["lr"] *= 0.5
        if not i % 25:
            cost, rows = (whole_set if any_match else metric)(net, tests, normal)
            if best is None or cost < best:
                last, best = i, cost
                torch.save(net.state_dict(), path)
            print(i, rows, "penalty", cost, "best", last, flush=True)
            if not cost or i - last >= 200:
                break
    print("chosen", last, checksum(path), "passed", best == 0, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kit", action="store_true")
    fit(p.parse_args().kit)
