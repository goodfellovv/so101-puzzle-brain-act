"""U237 and U238. Compare signed and appearance features of two overhead views."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.closed import PairedRest
from brain_act.corrective_policy import ReturnView
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_return import base, pairs, score, split, validate

PATH = MODELS / "u237.pt"


def train():
    assert not PATH.exists()
    torch.manual_seed(647814)
    net = ReturnView()
    static, shifted = pairs()
    a, old = split(static, 1536)
    b, fresh = split(shifted, 1536)
    reference = base(PairedRest(), "idle")
    before = score(reference, fresh)
    print("baseline", score(reference, old), before, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.01)
    best, last = 10**6, 0
    for step in range(1, 601):
        net.train()
        i, j = torch.randint(1536, (48,)), torch.randint(1536, (48,))
        u, v, y = [torch.cat([s[i], t[j]]) for s, t in zip(a, b, strict=True)]
        gain = torch.empty(96, 1, 1, 1).uniform_(0.92, 1.08) / 255
        x = net((v.float() * gain).clamp(0, 1), (u.float() * gain).clamp(0, 1))
        loss = F.cross_entropy(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step % 20:
            continue
        net.eval()
        p, q = score(net, old), score(net, fresh)
        print(step, p, q, flush=True)
        if (
            p[0] >= 253
            and q[0] >= 190
            and max(p[1], q[1]) <= 2
            and 2 * (192 - q[0]) <= 192 - before[0]
        ):
            torch.save(net.state_dict(), PATH)
            print("selected", step, checksum(PATH), "passed True", flush=True)
            return
        penalty = 256 - p[0] + 192 - q[0] + 2 * (p[1] + q[1])
        if penalty < best:
            best, last = penalty, step
        if step - last >= 160:
            break
    print("passed False", flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    if p.parse_args().test:
        validate(PATH, DATA / "u238.npz", network=ReturnView)
    else:
        train()
