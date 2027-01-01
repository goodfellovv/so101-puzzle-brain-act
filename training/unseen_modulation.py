"""U193. Train the wrist sighting layers on stored training observations."""

import torch
from torch.nn import functional as F

from brain_act.modulation import Modulation
from brain_act.pointing import Multiple
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_coherence_fit import DEV, TRAIN, holdouts, load
from training.unseen_focus import groups
from training.unseen_grip_data import MODELS
from training.unseen_spatial import cache, parent, score

LIMITS = (25, 28, 60, 21, 60, 28)
ORIGINAL = [(22, 3), (27, 10), (60, 13), (19, 3), (73, 9), (37, 3)]


def groups_with_edge(cfg):
    *data, edge = load(cfg)
    return tuple(data), tuple(x[edge] for x in data)


def sample(row, n):
    *_, base, y = row
    distance = (base[:, :2] - y[:, :2]).norm(dim=1)
    reliable = y[:, :2].norm(dim=1) < 2.25
    weights = (1 + 1.8 * (distance > 0.48)) * reliable
    ids = torch.multinomial(weights, n, replacement=True)
    return [t[ids] for t in row]


def risk(head, train, stage):
    batch = [sample(t, n) for t, n in zip(train, (64, 40, 56, 32), strict=True)]
    x, q, d, b, y = [torch.cat(a) for a in zip(*batch, strict=True)]
    out = head(x, q, d, b)
    delta = (out[:, :2] - y[:, :2]).norm(dim=1)
    robust = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.36)
    frontier = ((delta - 0.67) * 9).sigmoid().mean()
    reg = (out[:, :2] - b[:, :2]).square().sum(1).mean()
    return robust + stage * frontier + 0.42 * reg


def fit():
    prepare()
    torch.manual_seed(843021)
    path = MODELS / "u193.pt"
    assert not path.exists()
    frozen = parent()
    train = [
        cache(frozen, fields)
        for fields in (
            groups("train", "trio-train"),
            tuple(t[: 13 * 48 * 4] for t in groups("synthetic-train")),
            *groups_with_edge(TRAIN),
        )
    ]
    dev = [cache(frozen, fields) for fields in [*holdouts(), *groups_with_edge(DEV)]]
    net = Multiple([Modulation() for _ in range(3)]).eval()
    baseline = [score(net, row) for row in dev]
    assert [r[:2] for r in baseline] == ORIGINAL
    print("original", baseline, flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = None
    last = 0
    for step in range(1, 551):
        if step in (151, 301):
            optimizer.param_groups[0]["lr"] *= 0.52
        net.train()
        loss = sum(risk(head, train, min(0.22, step / 1100)) for head in net)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()
        if step % 25:
            continue
        net.eval()
        answer = [score(net, row) for row in dev]
        misses = [item[0] for item in answer]
        overflow = sum(
            max(0, n - limit) for n, limit in zip(misses, LIMITS, strict=True)
        )
        gross = sum(max(0, x[1] - y[1]) for x, y in zip(answer, ORIGINAL, strict=True))
        ok = not (gross or overflow)
        key = (gross, overflow, sum(misses[-2:]), sum(misses))
        print(step, misses, key, flush=True)
        if best is None or key < best:
            last, best = step, key
            if ok:
                torch.save(net.state_dict(), path)
                print("selected", last, checksum(path), "passed True", flush=True)
                return
        if step - last >= 150:
            break
    print("best step", last, best, "passed False", flush=True)


if __name__ == "__main__":
    fit()
