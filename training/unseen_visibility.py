"""Prefer missed opportunities over contacting an unrelated object."""

import torch
from torch.nn import functional as F

from brain_act.availability import Visibility
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_compare import load
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


@torch.no_grad()
def metric(net, tests, normal):
    def pred(x):
        return torch.cat([net(part).argmax(-1) for part in x.split(64)]).bool()

    x, y, gone = tests
    result = pred(x)
    cost = 0
    values = []
    for group in (~gone, gone):
        a, b = y[group], result[group]
        false = int((a & ~b).sum())
        reject = int((~a & ~b).sum())
        n = int(a.sum())
        m = int((~a).sum())
        cost += 2 * max(false - int(n * 0.01), 0) + max(0, m - m // 5 - reject)
        values.append([false, n, reject, m])
    for features, free in normal:
        bad = int((~pred(features) & free).sum())
        n = int(free.sum())
        cost += max(0, bad - int(n * 0.005))
        values.append([bad, n])
    return cost, values


def fit():
    prepare()
    torch.manual_seed(715091)
    path = MODELS / "u134.pt"
    if path.exists():
        raise FileExistsError(path)
    x, y, _ = read(DATA / "u133-fit.pt")
    tests = read(DATA / "u133-dev.pt")
    extra, *_ = load("u108train")
    normal = []
    for key in ("u80", "u108", "u112"):
        raw, _, _, free = load(key)
        normal.append((raw, free))
    net = Visibility()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    last, best = 0, None
    for i in range(1, 801):
        ids = torch.randint(len(y), (64,))
        more = torch.randint(len(extra), (12,))
        features = torch.cat([x[ids], extra[more]])
        target = torch.cat([y[ids].long(), torch.ones(len(more), 4, dtype=torch.long)])
        logits = net(features)
        loss = F.cross_entropy(
            logits.flatten(0, 1), target.flatten(), weight=torch.tensor([1.0, 4.5])
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if i in (275, 525):
            opt.param_groups[0]["lr"] *= 0.5
        if not i % 25:
            cost, rows = metric(net, tests, normal)
            if best is None or cost < best:
                last, best = i, cost
                torch.save(net.state_dict(), path)
            print(i, rows, "penalty", cost, "best", last, flush=True)
            if not cost or i - last >= 200:
                break
    print("chosen", last, checksum(path), "passed", best == 0, flush=True)


if __name__ == "__main__":
    fit()
