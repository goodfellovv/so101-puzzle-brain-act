"""Estimate the reliability of complementary image checks using training groups."""

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_quadrants import Relations, common, decisions
from training.unseen_terminal import compare, rates
from training.unseen_texture import read


class Reliability(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 2))

    def forward(self, code):
        vote = self.gate((code * 0.25).tanh())
        adjusted = torch.lerp(code[..., 0:1], code[..., 1:2], vote[..., 0:1].sigmoid())
        return adjusted + vote[..., 1:2]


class Mixture(nn.Module):
    def __init__(self, base, student, fuse):
        super().__init__()
        self.base = base
        self.student = student
        self.fuse = fuse

    def evidence(self, x):
        old = self.base(x)
        new, h = self.student(x, old)
        return torch.cat([old, new, self.student.classify(h)], -1)

    def forward(self, x):
        return self.fuse(self.evidence(x))


@torch.no_grad()
def examples(model, items):
    x, y = items
    tokens = torch.cat([model.evidence(v) for v in x.split(48)])
    return tokens, y, [torch.where(y == k)[0] for k in range(4)]


def loss(net, examples):
    x, y, pools = examples
    idx = torch.cat(
        [
            g[torch.randint(len(g), (n,))]
            for g, n in zip(pools, [60, 24, 24, 12], strict=True)
        ]
    )
    tokens = x[idx]
    yes = (y[idx] == 0).float()
    v = net(tokens).mean(1).flatten()
    old = tokens[..., 0].mean(-1)
    cost = F.binary_cross_entropy_with_logits(v, yes, pos_weight=torch.tensor(2.8))
    # More costly to disassemble correct pieces after a confident visual match.
    regulator = ((old.sigmoid() - v.sigmoid()).relu().square() * yes).mean()
    return cost + 1.6 * regulator


def compose(brain):
    model = Relations()
    source = MODELS / "u69.pt"
    assert (
        checksum(source)
        == "04c9bc992a6a2c21fd9185d763c0a1437b2ca7dece7010f695053e0695050eae"
    )
    model.load_state_dict(read(source))
    return Mixture(brain.board.verify.judge, model, Reliability()).eval()


def run():
    prepare()
    dest = MODELS / "u73.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(12711998)
    brain = load(MODELS / "u22.pt").brain
    dev = common("u68", range(8, 12))
    records = read(DATA / "u56.pt")
    counts = dev[-1].sum(-1).bincount()
    old = decisions(brain, dev)
    reference = rates(brain, records[2:])
    print("baseline", old.tolist(), reference, flush=True)
    master = compose(brain)
    brain.board.verify.judge = master
    full, _, bad = common("u68", range(8))
    x, y = records[0]
    a = examples(master, (x, torch.tensor([0, 0, 1, 2, 3])[y]))
    x, y = records[1]
    b = examples(master, (x, y.clamp_max(3)))
    c = examples(master, (full, bad.flatten()))
    net = master.fuse
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best = None
    for step in range(1, 501):
        net.train()
        objective = loss(net, a) + 0.55 * loss(net, b) + loss(net, c)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        if step % 25:
            continue
        net.eval()
        score = decisions(brain, dev)
        metrics = rates(brain, records[2:])
        _, ok = compare(metrics, reference)
        ok = (
            ok
            and score[0] <= old[0] + 1
            and score[1] - old[1] <= 0.03 * counts[1]
            and 3 * score[2] <= 2 * old[2]
            and not score[3]
        )
        gap = max(
            0.0,
            max(k - j for j, k in zip(reference[1], metrics[1], strict=True)) - 0.03,
        )
        cost = (
            metrics[0]
            + gap
            + metrics[2]
            + float((score[0] - old[0] - 1).clamp_min(0)) / 144
            + float(score[-1]) / 72
        )
        key = (bool(ok), -cost, -int(score.sum()))
        if best is None or key > best:
            best, last = key, step
            torch.save(net.state_dict(), dest)
        print(
            step, score.tolist(), metrics, "best", last, "passed", bool(ok), flush=True
        )
        if ok or step - last >= 150:
            break
    print("chosen", last, checksum(dest), "passed", bool(ok), flush=True)


if __name__ == "__main__":
    run()
