"""Train a separate visual correction proposal. Never connected to live control."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.reliability import Relations
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


@torch.no_grad()
def encode(net, x):
    stored = []
    for batch in x.split(48):
        _, h = net(batch, batch.new_zeros((*batch.shape[:-1], 1)))
        scores = net.classify(h)
        summary = torch.cat(
            [
                h.mean(1),
                h.amax(1),
                scores.mean(1),
                scores.amin(1),
                scores.amax(1),
                batch.mean(1),
            ],
            -1,
        )
        stored.append(summary)
    return torch.cat(stored)


def combine(items):
    return tuple(torch.cat(t) for t in zip(*items, strict=True))


def cohort(net, key, indices):
    def group(index):
        x, _, y = read(DATA / f"{key}-{index:02}.pt")
        return encode(net, x), y.flatten()

    return combine(group(i) for i in indices)


def supplement(net):
    (x, y), (a, b) = read(DATA / "u56.pt")[:2]
    return combine(
        [
            (encode(net, x), torch.tensor([0, 0, 1, 2, 3])[y]),
            (encode(net, a), b.clamp_max(3)),
        ]
    )


def pools(pair):
    x, y = pair
    return x, y, [torch.where(y == j)[0] for j in range(4)]


def loss(net, group):
    x, y, parts = group
    indices = torch.cat(
        [
            c[torch.randint(len(c), (n,))]
            for c, n in zip(parts, (48, 24, 16, 16), strict=True)
        ]
    )
    logits = net(x[indices])
    labels = y[indices]
    penalty = torch.tensor([1.2, 1.0, 1.7, 2.1])
    return F.cross_entropy(logits, labels, weight=penalty)


@torch.no_grad()
def measure(net, data):
    net.eval()
    x, y = data
    p = torch.cat([net(b) for b in x.split(128)]).argmax(-1)
    counts = y[p == 1].bincount(minlength=4)
    recall = float(counts[1] / (y == 1).sum())
    precision = float(counts[1] / counts.sum().clamp_min(1))
    passed = recall >= 0.8 and precision >= 0.9 and not counts[3]
    risk = max(0, 0.8 - recall) + 2 * max(0, 0.9 - precision) + 0.02 * float(counts[3])
    return risk, counts.tolist(), round(recall, 4), round(precision, 4), passed


def run():
    prepare()
    torch.manual_seed(2663067)
    weights = MODELS / "u163.pt"
    assert not weights.exists()
    ref = Relations().eval().requires_grad_(False)
    ref.load_state_dict(read(MODELS / "u69.pt"))
    train = pools(cohort(ref, "u68", range(8)))
    old = pools(supplement(ref))
    dev = cohort(ref, "u68", range(8, 12))
    net = nn.Sequential(
        nn.LayerNorm(211),
        nn.Linear(211, 48),
        nn.SiLU(),
        nn.Dropout(0.07),
        nn.Linear(48, 24),
        nn.SiLU(),
        nn.Linear(24, 4),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    last, best = 0, None
    for i in range(1, 501):
        net.train()
        objective = loss(net, train) + 0.45 * loss(net, old)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        if i % 25:
            continue
        result = measure(net, dev)
        key = (result[0], -result[2], -result[3])
        if best is None or key < best:
            torch.save(net.state_dict(), weights)
            last, best = i, key
        print(i, result, "chosen", last, flush=True)
        if result[-1] or i - last >= 150:
            break
    net.load_state_dict(read(weights))
    if not measure(net, dev)[-1]:
        print("dev failed")
        return
    valid = combine(cohort(ref, name, range(8)) for name in ("u70", "u75"))
    print("holdout", measure(net, valid), checksum(weights))


if __name__ == "__main__":
    run()
