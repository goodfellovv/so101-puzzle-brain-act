"""Verification with shared projections of four local cross-attention maps."""

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_terminal import rates
from training.unseen_terminal_check import choose
from training.unseen_texture import read


class Relations(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.LayerNorm(25), nn.Linear(25, 12), nn.SiLU(), nn.Linear(12, 10)
        )
        self.mix = nn.Sequential(
            nn.Linear(6 * 10, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.quality = nn.Linear(24, 1)
        self.classify = nn.Linear(24, 4)
        self.weight = nn.Parameter(torch.tensor([0.75]))

    def forward(self, x, history):
        z = self.encode(x[..., :150].unflatten(-1, (6, 25))).flatten(-2)
        h = self.mix(z)
        return self.weight * history + self.quality(h), h


class Compare(nn.Module):
    def __init__(self, base, student):
        super().__init__()
        self.base = base
        self.student = student

    def forward(self, x):
        return self.student(x, self.base(x))[0]


def common(prefix, numbers):
    groups = [read(DATA / f"{prefix}-{k:02d}.pt") for k in numbers]
    return tuple(torch.cat(t) for t in zip(*groups, strict=True))


@torch.no_grad()
def baseline(verify, x):
    return torch.cat([verify.judge(b) for b in x.split(64)])


@torch.no_grad()
def decisions(brain, items):
    x, order, truth = items
    logits = torch.cat([brain.board.verify.classify(b) for b in x.split(64)])
    values = logits.reshape(-1, 4).sigmoid()
    answer = torch.cat(
        [
            choose(brain, v, p)
            for v, p in zip(values.split(128), order.split(128), strict=True)
        ]
    )
    category = truth.sum(1)
    wrong = (category == 0) != (answer == 4)
    return category[wrong].bincount(minlength=4)


def prepare_data(head, train, original):
    x, _, y = train
    (a, c), (b, d) = original
    cls = torch.cat([torch.tensor([0, 0, 1, 2, 3])[c], d.clamp_max(3)])
    z = torch.cat([a, b])
    pools = []
    for feats, targets in ((x, y.flatten()), (z, cls)):
        pools.append(
            (
                feats,
                baseline(head, feats),
                targets,
                [torch.where(targets == i)[0] for i in range(4)],
            )
        )
    return pools


def loss(net, examples):
    x, h, y, groups = examples
    idx = torch.cat(
        [
            g[torch.randint(len(g), (n,))]
            for g, n in zip(groups, [40, 15, 20, 5], strict=True)
        ]
    )
    t = y[idx]
    pred, z = net(x[idx], h[idx])
    decision = F.binary_cross_entropy_with_logits(
        pred.mean(1).flatten(), (t == 0).float(), pos_weight=torch.tensor(2.4)
    )
    reason = F.cross_entropy(net.classify(z).mean(1), t)
    return decision + 0.32 * reason


def run():
    prepare()
    dest = MODELS / "u69.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(1309003)
    brain = load(MODELS / "u22.pt").brain
    new = common("u68", range(8))
    dev = common("u68", range(8, 12))
    records = read(DATA / "u56.pt")
    counts = dev[2].sum(-1).bincount()
    old = decisions(brain, dev)
    print("counts", counts.tolist(), "old", old.tolist(), flush=True)
    if old[2] < 0.3 * counts[2]:
        print("U68 stopped", flush=True)
        return
    initial = rates(brain, records[2:])
    print("U56", initial, flush=True)
    head = brain.board.verify
    train, other = prepare_data(head, new, records[:2])
    net = Relations()
    head.judge = Compare(head.judge, net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0045, weight_decay=0.01)
    best = None
    for step in range(1, 1501):
        net.train()
        objective = loss(net, train) + 0.8 * loss(net, other)
        optimizer.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        optimizer.step()
        if step in (500, 1000):
            optimizer.param_groups[0]["lr"] *= 0.5
        if step % 50:
            continue
        net.eval()
        score = decisions(brain, dev)
        penalties = [
            max(0, int(score[0] - old[0]) - 1),
            max(0, int(score[1] - old[1]) - 0.03 * int(counts[1])),
            int(score[3]),
        ]
        passed = sum(penalties) == 0 and score[2] <= 0.75 * old[2]
        if passed:
            more = rates(brain, records[2:])
            print("U56", more, flush=True)
            diff = max(v - u for u, v in zip(initial[1], more[1], strict=True))
            penalties += [
                max(0, more[0] - initial[0] - 0.005) * 200,
                max(0, diff - 0.03) * 100,
                more[2] * 100,
            ]
            passed = sum(penalties) == 0
        key = (int(passed), -float(score[2]) - 3 * sum(penalties), -int(score.sum()))
        if best is None or key > best:
            best, last = key, step
            torch.save(net.state_dict(), dest)
        print(step, score.tolist(), "best", last, "passed", bool(passed), flush=True)
        if passed or step - last >= 400:
            break
    print("chosen", last, checksum(dest), "passed", bool(passed), flush=True)


if __name__ == "__main__":
    run()
