"""Fit ACT's joint choice over retrieval and empty-hand motor proposals."""

import torch
from torch.nn import functional as F

from brain_act.availability import Approval
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS


def examples():
    intentions, confirmed = torch.cartesian_prod(torch.arange(10), torch.arange(2)).T
    # Training labels only, using the original motor vocabulary.
    teacher = torch.where((intentions == 1) & (confirmed == 0), 8, intentions)
    return F.one_hot(intentions, 10).float(), F.one_hot(confirmed, 2).float(), teacher


def fit():
    prepare()
    torch.manual_seed(9746152)
    path = MODELS / "u135.pt"
    if path.exists():
        raise FileExistsError(path)
    net = Approval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.04)
    a, b, t = examples()
    best, last = 0, 0
    for i in range(1, 301):
        preds = net(a, b)
        opt.zero_grad()
        F.cross_entropy(preds, t).backward()
        opt.step()
        if i % 10:
            continue
        with torch.no_grad():
            chosen = net(a, b).argmax(1)
            count = int((chosen == t).sum())
        if count > best:
            best, last = count, i
            torch.save(net.state_dict(), path)
        print(i, count, "correct", flush=True)
        if count == len(t) or i - last >= 80:
            break
    print("chosen", last, checksum(path), "passed", best == len(t), flush=True)


if __name__ == "__main__":
    fit()
