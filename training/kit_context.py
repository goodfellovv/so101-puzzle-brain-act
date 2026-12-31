"""Train a shared set model on proposed visual evidence from K01 only."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.catalogue import ContextInventory
from brain_act.kit import load
from training.kit_data import OUT, prepare
from training.kit_refine import inventory_score, signals


def augment(x, labels):
    # Simulate multiple observations of a single fragment and remove the replaced
    # identity. A duplicated observation is never a new part.
    n = x.shape[0]
    labels = labels.flatten(1).clone()
    row = torch.arange(n)
    present = (torch.rand_like(labels) + labels * 2).topk(2).indices
    absent = (torch.rand_like(labels) - 2 * labels).argmax(1)
    source, other = present.T
    chosen = torch.rand(n) < 0.27
    owner = row[chosen]
    old = source[chosen]
    novel = other[chosen]
    scores = x[owner].clone()
    old_score = scores[torch.arange(len(owner)), :, old, 0]
    new_score = scores[torch.arange(len(owner)), :, novel, 0]
    mask = old_score > new_score
    left = scores.permute(0, 2, 1, 3)
    r = torch.arange(len(owner))
    left[r, novel] = torch.where(mask[:, :, None], left[r, old], left[r, novel])
    left[r, old] = left[r, absent[chosen]]
    x[owner] = left.transpose(1, 2)
    labels[owner, old] = 0
    return x, labels.unflatten(1, (2, 4))


def fit():
    prepare()
    torch.manual_seed(381256)
    net = load(OUT / "k10.pt")
    brain = net.brain
    brain.load_state_dict(torch.load(OUT / "candidate-brain.pt", weights_only=True))
    data, y = signals(brain, "train")
    dev = signals(brain, "dev")
    m = ContextInventory()
    m.load_state_dict(brain.inventory.state_dict(), strict=False)
    m.consensus[-1].weight.data.zero_()
    m.consensus[-1].bias.data.zero_()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0045)
    best, done = inventory_score(m, dev)
    saved = deepcopy(m.state_dict())
    last = 0
    for it in range(1, 751):
        if done:
            break
        ids = torch.randint(len(y), (48,))
        x, truth = augment(data[ids], y[ids])
        logits, count = m.decode(x)
        loss = F.binary_cross_entropy_with_logits(logits, truth)
        loss += 0.55 * F.cross_entropy(
            count.flatten(0, 1), truth.sum(-1).long().flatten()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("update", it, end=" ")
            score, done = inventory_score(m, dev)
            if score > best or done:
                last, best, saved = it, score, deepcopy(m.state_dict())
                torch.save(saved, OUT / "k18-inventory.pt")
            if it - last >= 200:
                break
    m.load_state_dict(saved)
    _, done = inventory_score(m, dev)
    print("gate", done)
    if done:
        brain.inventory = m
        torch.save(net.state_dict(), OUT / "k18.pt")


if __name__ == "__main__":
    fit()
