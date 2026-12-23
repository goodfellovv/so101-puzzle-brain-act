"""Offline return learning and synthetic attention curriculum for the top camera."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import ClosedController, load_motor
from brain_act.floating import load
from training.auto_opening import language
from training.auto_reference import SOURCE
from training.closed_data import DATA, OUT, prepare
from training.neural_core import fit, hot


def sequence(b, n):
    t = torch.arange(n)[None]
    depart = torch.randint(1, 16, (b, 1))
    home = torch.randint(30, n - 10, (b, 1))
    idle = (t < depart) | (t >= home)
    observed = idle.float()
    # Ambiguous overhead poses, isolated false positives and gradual return.
    k = torch.randint(17, 26, (b, 1))
    observed[(t >= k) & (t < k + torch.randint(0, 4, (b, 1)))] = 1.0
    observed = torch.where(t == home, torch.rand_like(observed), observed)
    observed = (observed + torch.randn_like(observed) * 0.08).clamp(0, 1)
    return observed[:, :, None], home


def temporal(net):
    opt = torch.optim.AdamW(net.parameters(), lr=0.019)
    check, boundary = sequence(256, 96)
    for it in range(600):
        x, end = sequence(64, 58)
        label = (torch.arange(x.size(1))[None] >= end + 6).long()
        y, _ = net(x, torch.zeros(len(x), 12))
        loss = F.cross_entropy(y.transpose(1, 2), label)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (it + 1) % 25 == 0:
            with torch.no_grad():
                logits, _ = net(check, torch.zeros(len(check), 12))
                t = logits.argmax(-1).float().argmax(1)
                ok = (t >= boundary[:, 0]) & (t < boundary[:, 0] + 10)
                passed = int(ok.sum())
                print("sequence", it + 1, passed, "/ 256")
                if passed >= 254:
                    return
    raise RuntimeError("temporal detection")


def judge(m):
    # Outcome supervision on noisy partial assemblies. No control lengths.
    x = []
    y = []
    for active, rest, hit, full, tries in itertools.product(
        range(2), range(2), range(2), range(2), range(4)
    ):
        if full and not hit and active:
            continue
        if not active and (tries or hit or rest):
            continue
        event = (
            4
            if not active
            else 0
            if not rest
            else 5
            if full
            else 1
            if hit
            else 3
            if tries == 3
            else 2
        )
        for _ in range(18):
            attempts = torch.eye(4)[tries, 1:]
            visual = torch.tensor([hit, full], dtype=torch.float32)
            noisy = (visual + torch.randn(2).clamp(-2, 2) * 0.10).clamp(0, 1)
            x.append(
                torch.cat(
                    [torch.tensor([active, rest]), noisy, attempts, torch.rand(1)]
                )
            )
            y.append([event])
    fit(m.judge, torch.stack(x), torch.tensor(y), [6], lr=0.022)
    labels = torch.tensor([[1, 1], [0, 0], [1, 0], [0, 0], [0, 0], [1, 0]])
    fit(m.recurrent, torch.eye(6), labels, [2, 2], lr=0.2)
    a, b = torch.cartesian_prod(torch.arange(6), torch.arange(4)).T
    # Memory stores the first, second or third attempt.
    dest = torch.where(
        a == 0,
        b.clamp_min(1),
        torch.where(a == 2, (b + 1).clamp(1, 3), torch.ones_like(b)),
    )
    fit(
        m.history,
        torch.cat([hot(a, 6), hot(b, 4)[:, 1:]], 1),
        dest[:, None] - 1,
        [3],
        lr=0.03,
    )
    a, b, c = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(6)).T
    features = torch.cat([a[:, None], b[:, None], hot(c, 6)], 1)
    avoid = ((c == 3) & b.bool()) | ((c == 0) & a.bool()) | ((c == 2) & a.bool())
    opt = torch.optim.AdamW(m.penalty.parameters(), lr=0.08)
    for _ in range(60):
        loss = F.binary_cross_entropy_with_logits(
            m.penalty(features).flatten(), avoid.float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.equal((m.penalty(features).flatten() > 0), avoid)


def reward():
    samples = np.load(DATA / "order.npy")
    global_loss = 1 - samples[:, -1].mean()
    # Shrink conditional estimates to reduce variance from rarely used releases.
    q = np.full((16, 4), -10.0)
    for mask in range(14, -1, -1):
        for c in range(4):
            if mask & (1 << c):
                continue
            data = samples[(samples[:, 0] == c) & (samples[:, 1] == mask)]
            loss = (6 * global_loss + (1 - data[:, -1]).sum()) / (6 + len(data))
            nxt = mask | (1 << c)
            q[mask, c] = -loss + (q[nxt].max() if nxt < 15 else 0)
    print("first action returns", q[0])
    for mask in range(15):
        current = mask
        for _ in range(4):
            if current == 15:
                break
            choice = q[current].argmax()
            current |= 1 << choice
        assert current == 15
    return torch.tensor(q, dtype=torch.float32)


def preferences(m, original):
    q = reward()
    s = m.site
    for target, source in [
        (s.support, original.support),
        (s.location, original.readout),
        (s.refine, original.refine),
    ]:
        target.load_state_dict(source.state_dict())
    with torch.no_grad():
        s.prior.copy_(original.prior)
        occ = torch.rand(16384, 4)
        scores = -(occ.sum(1, True) - 0.982 * occ) * 144 + q[0] * 110
        design = torch.cat([occ, torch.ones(len(occ), 1)], 1)
        w = torch.linalg.lstsq(design.double(), scores.double()).solution
        s.score.weight.copy_(w[:-1].T)
        s.score.bias.copy_(w[-1])
    seen = torch.cartesian_prod(*[torch.arange(2) for _ in range(4)])
    blocked = torch.cat([torch.zeros(1, 4), torch.eye(4)], 0)
    options = torch.cartesian_prod(torch.arange(16), torch.arange(5), torch.arange(5))
    i, j, k = options.T
    valid = ((k == 0) | (i == 0)) & ((j == 0) | (k == 0))
    i, j, k = [a[valid] for a in (i, j, k)]
    mask = seen[i] @ torch.tensor([1, 2, 4, 8])
    inputs = torch.cat([seen[i], blocked[j], blocked[k]], 1)
    estimates = q[mask] - blocked[j] + blocked[k]
    labels = estimates.argmax(1)
    x = inputs.repeat(16, 1)
    x[:, :4] = (x[:, :4] + torch.randn_like(x[:, :4]).clamp(-2.2, 2.2) * 0.115).clamp(
        0, 1
    )
    fit(m.value, x, labels.repeat(16)[:, None], [4], steps=1300, lr=0.014)


def train(motor="feedback"):
    prepare()
    net = ClosedController(load_motor(OUT / f"{motor}.pt"))
    m = net.brain
    old = load(SOURCE).brain
    m.adapt.load_state_dict(torch.load(OUT / "top.pt", weights_only=True))
    for label in ("view", "idle", "instruction"):
        getattr(m, label).load_state_dict(getattr(old, label).state_dict())
    m.board.load_state_dict(
        {k: v for k, v in old.board.state_dict().items() if not k.startswith("motion.")}
    )
    language(m.goal)
    preferences(m, old.site)
    judge(m)
    temporal(m.trace)
    torch.save(m.state_dict(), OUT / "brain.pt")
    torch.save(net.state_dict(), OUT / f"policy-{motor}.pt")


if __name__ == "__main__":
    import sys

    train(*sys.argv[1:])
