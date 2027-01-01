"""U181-U183. Distil choices on uncertain inventories using student rollouts."""

from argparse import ArgumentParser

import torch
from torch.nn import functional as F

from brain_act.utility import CalibratedValue
from evaluate import checksum
from training.unseen_chance import grade
from training.unseen_grip_data import MODELS
from training.unseen_occupancy import datasets, frozen
from training.unseen_patience import create
from training.unseen_similar import DEV, TRAIN, inputs
from training.unseen_texture import read


@torch.no_grad()
def vision(resolver, data, novel=True):
    x, old, y = data
    p = torch.cat(
        [resolver(f, r) for f, r in zip(x.split(32), old.split(32), strict=True)]
    ).sigmoid()
    if novel:
        return p[:, 2], y.bool()
    return p.flatten(0, 1), y.flatten(0, 1).bool()


@torch.no_grad()
def run_policy(net, p, truth):
    k = len(truth)
    first = torch.cat([torch.zeros(1, 4), torch.eye(4)])[:, None] * truth[None]
    first = first.reshape(-1, 4)
    present = truth.repeat(5, 1)
    belief = p.repeat(5, 1)
    h = torch.zeros(len(first), 4, 12)
    prev = torch.zeros_like(first)
    done = torch.zeros_like(present)
    foreign = torch.zeros(len(first), dtype=torch.bool)
    active = ~foreign
    for _ in range(6):
        x = torch.stack([done.float(), prev, first, belief], -1)
        scores, h = net(x[:, None], h)
        choice = scores[:, 0].argmax(1)
        selected = F.one_hot(choice, 5)[:, :4].bool() & active[:, None]
        done |= selected & present
        foreign |= (selected & ~present).any(-1)
        active &= choice != 4
        prev = selected.float()
        first = torch.zeros_like(first)
    missed = (present & ~done).any(1)
    failure = missed | foreign | active
    return torch.stack([failure, missed, foreign, active], 1).view(5, k, 4)


def metric(net, p, t):
    fail, _, other, _ = run_policy(net, p, t).unbind(-1)
    size = t.sum(1)
    return (
        int(fail.sum()),
        int(fail[:, size == 4].sum()),
        int(fail[:, size == 0].sum()),
        int(other.sum()),
    )


def baseline():
    head, resolver = frozen()
    net = create("u116").eval().requires_grad_(False)
    return head, resolver, net


def inspect():
    head, resolver, net = baseline()
    p, y = vision(resolver, inputs(TRAIN))
    output = run_policy(net, p, y)
    number = head.count(p.sort(-1).values).argmax(-1)
    right = ((p > 0.5) == y).all(1) & (number == y.sum(1))
    missed = output[:, :, 1].any(0)
    complete = missed & right
    lowest = p.masked_fill(~y, 1.0).amin(1)
    uncertain = missed & (lowest >= 0.30) & (lowest <= 0.70)
    print(
        "trials, incorrect, skipped, foreign, unfinished",
        output.numel() // 4,
        *output.sum((0, 1)).tolist(),
    )
    print(
        "scenes",
        len(p),
        "correct inventory but skipped",
        int(complete.sum()),
        "uncertain skips",
        int(uncertain.sum()),
    )
    print("passed", bool(complete.any() or uncertain.sum() >= 8))


@torch.no_grad()
def histories(student, teacher, data, w):
    p, y = data
    idx = torch.cat(
        [torch.randint(len(y), (48,)), torch.multinomial(w, 48, replacement=True)]
    )
    p, y = p[idx], y[idx]
    prior = F.one_hot((torch.rand_like(p) + y).argmax(1), 4).float() * y
    prior *= torch.rand(len(p), 1) > 0.25
    blocked = y & (torch.rand_like(p) < 0.12)
    success = torch.rand_like(p) * 0.65 + 0.30
    placed = torch.zeros_like(y)
    prev = torch.zeros_like(p)
    h = torch.zeros(len(p), 4, 12)
    expert = h.clone()
    xs, ys = [], []
    for _ in range(9):
        quality = (placed.float() + torch.randn_like(p) * 0.06).clamp(0, 1)
        x = torch.stack([quality, prev, prior, p], -1)
        label = torch.stack([quality, prev, prior, y.float()], -1)
        out, h = student(x[:, None], h)
        target, expert = teacher(label[:, None], expert)
        xs.append(x)
        ys.append(target[:, 0])
        choice = out[:, 0].argmax(1)
        guide = target[:, 0].argmax(1)
        use_teacher = (torch.rand(len(p)) < 0.2) | (choice == 4)
        prev = F.one_hot(torch.where(use_teacher, guide, choice), 5)[:, :4].float()
        placed |= prev.bool() & (torch.rand_like(p) < success) & y & ~blocked
        placed &= torch.rand_like(p) > 0.01
        prior = torch.zeros_like(prior)
    return torch.stack(xs, 1), torch.stack(ys, 1), y


def train():
    head, resolver, net = baseline()
    path = MODELS / "u182.pt"
    assert not path.exists()
    torch.manual_seed(127182)
    student = CalibratedValue(net)
    opt = torch.optim.AdamW(student.confidence.parameters(), lr=0.004)
    sets = [vision(resolver, inputs(TRAIN))]
    sets.extend([vision(resolver, p, False) for p in datasets(head, False)])
    data = tuple(torch.cat(t) for t in zip(*sets, strict=True))
    p, _ = data
    w = (p * (1 - p)).amax(1) + 0.0001
    dev = vision(resolver, inputs(DEV))
    a, b, c, d = metric(net, *dev)
    print("baseline failures, full, empty, foreign", a, b, c, d, flush=True)
    best, last = None, 0
    for i in range(401):
        if i and not i % 25:
            n, m, e, f = metric(student, *dev)
            deficit = sum(
                max(0, g)
                for g in (n - int(0.95 * a), m - int(0.90 * b), e - c, f - d - 2)
            )
            key = (deficit, n, m, f)
            if best is None or key < best:
                torch.save(student.confidence.state_dict(), path)
                best, last = key, i
            print(i, (n, m, e, f), "deficit", deficit, flush=True)
            if deficit == 0 or i - last >= 150 or i >= 400:
                break
        x, y, present = histories(student, net, data, w)
        out, _ = student(x, torch.zeros(len(x), 4, 12))
        cost = F.smooth_l1_loss(out, y)
        cls = student.confidence(x[:, 0, :, 3])
        cost = cost + 0.025 * F.binary_cross_entropy_with_logits(cls, present.float())
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(student.confidence.parameters(), 2)
        opt.step()
    print(
        "selected",
        last,
        checksum(path),
        "passed",
        bool(last > 0 and best[0] == 0),
        flush=True,
    )


def check():
    _, resolver, net = baseline()
    student = CalibratedValue(net)
    student.confidence.load_state_dict(read(MODELS / "u182.pt"))
    old, new = 0, 0
    ok = True
    for name, n in [("u91", 12), ("u136", 8)]:
        data = vision(resolver, inputs((name, 0, 0, n)))
        a, b = [metric(m, *data) for m in [net, student]]
        print(name, a, b, flush=True)
        old += a[0]
        new += b[0]
        ok &= b[1] <= a[1] and b[2] <= a[2] and b[3] <= a[3] + 2
    lost, results, late = grade(student)
    print("control", lost, results, late)
    print("passed", ok and new <= 0.95 * old and not lost)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("task", choices=["inspect", "train", "check"])
    args = p.parse_args()
    {"inspect": inspect, "train": train, "check": check}[args.task]()
