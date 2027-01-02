"""U231. Learn to withhold a grasp after the initially requested part disappears."""

import torch
from torch.nn import functional as F

from brain_act.availability import Visibility
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_compare import load
from training.unseen_disappearance import DEV, TRAIN, labels
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

MODEL = MODELS / "u231.pt"


def examples(cfg):
    x, y, gone = read(DATA / f"{cfg[-1]}.pt")
    requested = torch.zeros_like(y)
    for i in range(len(x)):
        body, index, remaining = labels(cfg[0], i)
        assert bool(gone[i]) == (index is not None)
        assert torch.equal(torch.tensor(remaining), y[i])
        if index is not None:
            requested[i, body[index]] = True
    assert not (requested & y).any() and torch.equal(requested.any(1), gone)
    return x, y, gone, requested


@torch.no_grad()
def measure(network, probe, normal):
    def denied(x):
        return torch.cat([network(xs).argmax(-1) == 0 for xs in x.split(48)])

    x, y, gone, requested = probe
    refusal = denied(x)
    cost = 0
    rows = []
    for group in (~gone, gone):
        valid = y[group]
        false = int((refusal[group] & valid).sum())
        rejected = int((refusal[group] & ~valid).sum())
        n = int(valid.sum())
        m = int((~valid).sum())
        rows.append((false, n, rejected, m))
        cost += 2 * max(false - n // 100, 0)
        if torch.equal(group, gone):
            cost += max(m - m // 5 - rejected, 0)
    removed = int((refusal & requested).sum())
    n = int(requested.sum())
    rows.append((removed, n))
    cost += max(n - n // 5 - removed, 0)
    for features, free in normal:
        bad = int((denied(features) & free).sum())
        n = int(free.sum())
        rows.append((bad, n))
        cost += max(bad - n // 200, 0)
    return cost, rows


def run():
    prepare()
    assert not MODEL.exists()
    torch.manual_seed(614093)
    x, y, gone, removed = examples(TRAIN)
    test = examples(DEV)
    extra, *_ = load("u108train")
    normal = []
    for name in ("u80", "u108", "u112"):
        raw, _, _, free = load(name)
        normal.append((raw, free))
    net = Visibility()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    last, best = 0, None
    for step in range(1, 801):
        ids = torch.randint(len(y), (64,))
        more = torch.randint(len(extra), (16,))
        inputs = torch.cat([x[ids], extra[more]])
        target = torch.cat([y[ids].long(), torch.ones(len(more), 4, dtype=torch.long)])
        visible = target.bool()
        lost = torch.cat([gone[ids], torch.zeros(len(more), dtype=torch.bool)])
        missing = torch.cat([removed[ids], torch.zeros(len(more), 4, dtype=torch.bool)])
        weight = (1.0 + 5 * visible.float() + 1.5 * missing.float()) * (
            visible | lost[:, None]
        )
        element = F.cross_entropy(net(inputs).transpose(1, 2), target, reduction="none")
        loss = (weight * element).sum() / weight.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step in (250, 500):
            opt.param_groups[0]["lr"] *= 0.5
        if not step % 25:
            cost, rows = measure(net, test, normal)
            print(step, rows, "penalty", cost, flush=True)
            if best is None or cost < best:
                last, best = step, cost
            if not cost:
                torch.save(net.state_dict(), MODEL)
                print("selected", last, checksum(MODEL), "passed True", flush=True)
                return
            if step - last >= 175:
                break
    print("best", last, best, "passed False", flush=True)


if __name__ == "__main__":
    run()
