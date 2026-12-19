"""Supervised examples for the ACT's event, memory and temporal-query layers."""

import itertools

import torch
from torch.nn import functional as F

from brain_act.neural import RecurrentQuery
from training.neural_readout import C


def hot(x, n):
    return F.one_hot(x, n).float()


def fit(net, x, y, parts, steps=600, lr=0.03):
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    for i in range(steps):
        j = torch.randint(len(x), (min(768, len(x)),))
        out = net(x[j]).split(parts, dim=1)
        loss = sum(F.cross_entropy(a, b) for a, b in zip(out, y[j].T))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 10 == 9 or i == steps - 1:
            with torch.no_grad():
                z = net(x).split(parts, dim=1)
                errors = int(
                    (torch.stack([p.argmax(1) for p in z], 1) != y).any(1).sum()
                )
                if not errors:
                    print("fit", parts, len(x), "steps", i + 1, flush=True)
                    return
    raise RuntimeError(f"unlearned classes {parts} {errors} / {len(x)}")


def history(m):
    tokens = torch.cat([torch.eye(64), torch.zeros(1, 64)])
    groups = torch.tensor([0] + [1] * 3 + [2] * 18 + [3] * 36 + [4, 5, 3, 3, 3, 3, 6])
    previous = torch.tensor([3] * 4 + [i % 3 for i in range(18)] + [3] * 43)
    fit(m.previous, tokens, previous[:, None], [4], lr=0.15)
    fit(m.group, tokens, groups[:, None], [7], lr=0.15)
    lengths = [80, 145, 288, 156, 52, 16, 0]
    rows = []
    for group, n in enumerate(lengths):
        for t in range(int(group != 6), n + 1):
            for jaw in [-0.17, 0, 0.07, 0.22, 0.29, 0.49, 1.7]:
                y = 0
                if group == 6:
                    y = 1
                elif group == 0 and t == 40:
                    y = 2
                elif t == n:
                    y = [3, 4 if jaw > 0.15 else 5, 4 if jaw > 0.15 else 5, 6, 6, 6][
                        group
                    ]
                rows.append([group, t, jaw, y])
    g, t, jaw, l = torch.tensor(rows).T
    x = torch.cat([hot(g.long(), 7), hot(t.long(), 289)[:, 1:], jaw[:, None]], 1)
    # Balance the small number of examples at action boundaries.
    ids = torch.cat([torch.arange(len(x)), (l != 0).nonzero().flatten().repeat(80)])
    fit(m.boundary, x[ids], l.long()[ids, None], [7], lr=0.015)
    rows = []
    for e in range(7):
        for t in range(289):
            if (
                (e == 0 and t in (0, 288))
                or (e == 2 and t != 40)
                or (e == 1 and t != 0)
            ):
                continue
            r = t if e in (0, 2) else 0
            rows.append([e, t, r, r // 16, r % 16])
    e, t, *out = torch.tensor(rows).T
    x = torch.cat([hot(e, 7), hot(t, 289)[:, 1:]], 1)
    fit(m.query, x, torch.stack(out, 1), [288, 18, 16], lr=0.18)
    e, k, cell = torch.cartesian_prod(
        torch.arange(7), torch.arange(6), torch.arange(8)
    ).T
    write = torch.tensor([0, 1, 0, 2, 3, 1, 1])[e]
    write[(e == 4) & (k >= 3) & (cell < 4)] = 4
    fit(
        m.write,
        torch.cat([hot(e, 7), hot(k, 6), hot(cell, 8)], 1),
        write[:, None],
        [5],
        lr=0.025,
    )
    fit(m.frame, hot(e, 7), (e == 2).long()[:, None], [2], lr=0.14)
    q = torch.randn(128, 6)
    m.finger.weight.data.copy_(
        torch.linalg.lstsq(q, F.pad(q[:, 4:5], (0, 5))).solution.T
    )
    m.finger.bias.data.zero_()


def transitions(m):
    rows = []
    for old in range(65):
        events = [0]
        if old == 64:
            events = [1]
        elif old == 0:
            events.extend([2, 3])
        elif old < 22:
            events.extend([4, 5])
        else:
            events.append(6)
        for e, v, g, c in itertools.product(events, range(3), range(6), range(8)):
            label = old
            if e == 1:
                label = 0
            if e == 3:
                label = 1 + v
            if e == 4:
                f = 3 - old if old <= 3 else 3 + (old - 4) % 3
                if c >= 4:
                    label = 60 + c - 4
                elif g < 3:
                    label = 4 + 3 * f + g
                elif old > 3:
                    label = 22 + c * 9 + ((old - 4) % 3) * 3 + g - 3
                else:
                    continue
            if e == 5:
                label = 58
            if e == 6:
                label = 59
            rows.append([old, e, v, g, c, label])
    k, e, v, g, c, y = torch.tensor(rows).T
    x = torch.cat([hot(k, 65)[:, :64], hot(e, 7), hot(v, 3), hot(g, 6), hot(c, 8)], 1)
    fit(m.cell, x, y[:, None], [64], lr=0.02)


if __name__ == "__main__":
    torch.manual_seed(456950)
    m = RecurrentQuery()
    history(m)
    transitions(m)
    torch.save(m.state_dict(), C + "core.pt")
