"""Fit third-collection command, in-grasp orientation and completion networks."""

import argparse
from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.kit import KitBrain, load
from brain_act.neural import text_input
from library_scene import ROOT
from training.kit_data import OUT, prepare
from trio_scene import ALL


def read(key):
    return torch.load(ROOT / (key + ".pt"), weights_only=True)


def language():
    torch.manual_seed(512394)
    brain = KitBrain(kits=3)
    commands = [
        s for text in ALL for s in (text, text[:-1], text.lower(), text.lower()[:-1])
    ]
    x = torch.cat([text_input(s) for s in commands]) / 128
    y = torch.arange(18).repeat_interleave(4)
    goal, piece = torch.cartesian_prod(torch.arange(18), torch.arange(4)).T
    query = torch.cat([torch.eye(18)[goal], torch.eye(4)[piece]], 1)
    target = [goal % 6, torch.zeros_like(goal), piece]
    opt = torch.optim.AdamW(
        [*brain.instruction.parameters(), *brain.goal.parameters()], lr=0.008
    )
    for it in range(501):
        pred = brain.instruction(x)
        fields = brain.goal(query).split([6, 4, 4], -1)
        if (pred.argmax(1) == y).all() and all(
            (z.argmax(1) == t).all() for z, t in zip(fields, target, strict=True)
        ):
            print("language exact", len(y), len(goal), "updates", it, flush=True)
            torch.save(
                (brain.instruction.state_dict(), brain.goal.state_dict()),
                OUT / "dogs-text.pt",
            )
            return
        if it == 500:
            break
        loss = F.cross_entropy(pred, y) + sum(
            F.cross_entropy(z, t) for z, t in zip(fields, target, strict=True)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise ValueError("Text or goal mismatch")


def contact():
    torch.manual_seed(514795)
    m = load(OUT / "k30.pt").act.contact

    def pairs(i):
        return tuple(
            torch.cat(t)
            for t in zip(read(f"held-{i}"), read(f"dogs-held-{i}"), strict=True)
        )

    x, q, y = pairs(0)
    a, b, t = pairs(1)
    opt = torch.optim.AdamW([*m.read.parameters(), *m.shift.parameters()], lr=0.0015)
    last = 0
    best = (-1, -10)
    for i in range(901):
        if i % 50 == 0:
            with torch.no_grad():
                correct = m.read(a).argmax(1) == t[:, 0]
                errors = (m.shift(b)[:, 0] - t[:, 1]).abs()
                rates = [
                    float(correct[t[:, 2].long() // 4 == k].float().mean())
                    for k in range(3)
                ]
                medians = [
                    float(errors[t[:, 2].long() // 4 == k].median()) for k in range(3)
                ]
                metric = min(rates), -max(medians)
                print(i, "orientation", rates, "median mm", medians, flush=True)
                if metric > best:
                    best, last = metric, i
                    torch.save(deepcopy(m.state_dict()), OUT / "dogs-contact.pt")
                if best[0] >= 0.98 and best[1] > -0.60:
                    print("contact gate", True)
                    return
                if i - last >= 250 or i == 900:
                    break
        idx = torch.randint(len(y), (96,))
        loss = F.cross_entropy(
            m.read(x[idx] + 0.02 * torch.randn_like(x[idx])), y[idx, 0].long()
        )
        loss += F.smooth_l1_loss(m.shift(q[idx])[:, 0], y[idx, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("contact gate", False)


def boards():
    torch.manual_seed(852070)
    m = load(OUT / "k30.pt").brain.board

    def pairs(key, features, n):
        x, y = read(key)
        ref = x[: 8 * features].reshape(8, features, 4, 3, 24, 24).mean(0)
        z = torch.stack([x, ref[torch.arange(len(x)) % features]], 2).flatten(0, 1)
        labels = y.flatten()
        return ref, z[: n * 4], labels[: n * 4], z[n * 4 :], labels[n * 4 :]

    base, train, y, a, b = pairs("board", 12, 768)
    dogs, more, t, c, d = pairs("dogs-board", 6, 384)
    prototypes = torch.cat([base, dogs]).transpose(0, 1)
    train, y = torch.cat([train, more]), torch.cat([y, t])
    opt = torch.optim.AdamW(m.verify.parameters(), lr=0.0004)
    best, last = -100, 0
    for i in range(601):
        if i % 50 == 0:
            ok = True
            quality = 0
            with torch.no_grad():
                for label, test, target in [("known", a, b), ("dogs", c, d)]:
                    result = torch.cat([m.compare(row) for row in test.split(64)]) > 0
                    rates = [
                        float(result[target == k].float().mean()) for k in range(7)
                    ]
                    bad = float(result[target >= 3].float().mean())
                    print(
                        "board",
                        i,
                        label,
                        [round(z, 4) for z in rates],
                        "false",
                        bad,
                        flush=True,
                    )
                    ok = ok and rates[0] >= 0.94 and bad <= 0.01
                    quality += rates[0] - 2 * bad - 0.55 * rates[1] - 0.12 * rates[2]
            if quality > best or ok:
                best, last = quality, i
                torch.save(
                    (prototypes, deepcopy(m.verify.state_dict())), OUT / "dogs-board.pt"
                )
            if ok or i - last >= 150 or i == 600:
                print("board gate", ok)
                return
        idx = torch.randint(len(y), (64,))
        loss = F.binary_cross_entropy_with_logits(
            m.compare(train[idx]), (y[idx] == 0).float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("component", choices=["contact", "board", "language"])
    {"contact": contact, "board": boards, "language": language}[
        p.parse_args().component
    ]()
