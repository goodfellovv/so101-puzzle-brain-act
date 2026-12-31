"""Fit masked references on partially hidden training artwork and calibrate voting."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.catalogue import VisibleAttention
from brain_act.kit import load
from library_scene import ROOT
from training.kit_curriculum import COUNT
from training.kit_data import OUT, dataset, prepare
from training.kit_refine import body_class, cache, inventory_score, signals
from training.neural_priority import SITES


def extra():
    y = torch.tensor(np.load(ROOT / "occlusion-labels.npy"), dtype=torch.float32)
    assert len(y) == COUNT
    return torch.from_numpy(np.load(ROOT / "occlusion.npy", mmap_mode="c")), y


@torch.no_grad()
def proposals(view, source, centers):
    rows, classes = [], []
    for z, b in zip(source.split(8), centers.split(8), strict=True):
        x = (z.float() / 255 - 0.55) * 3
        _, ix, h, _, _ = view.retrieve(x)
        xy = SITES[ix] + h[:, :, 1:3] * 0.008
        dist = torch.cdist(b[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist")
        weights = h[:, None, :, 0] - (dist > 0.005) * 1e3
        indices = torch.stack([weights.argmax(2), dist.argmin(2)], -1).flatten(1)
        p = xy.gather(1, indices[:, :, None].expand(-1, -1, 2))
        p = (p - torch.tensor([0.02, -0.16])) / 0.002
        q = view.appearance.query(x, p)
        rows.append(q.flatten(0, 1).half())
        classes.append(body_class(b).repeat_interleave(2, dim=1).flatten())
    return torch.cat(rows), torch.cat(classes)


@torch.no_grad()
def validate(m, dev):
    q, h, _, y = dev
    v = torch.cat([m.view.appearance.classify(z.float()) for z in q.split(8)])
    target = F.one_hot(y[:, :, 4].long(), 8).amax(1).reshape(-1, 2, 4).float()
    return m.inventory.signals(h, v), target


def train_keys(brain):
    raw, y = extra()
    x, t = dataset("train")
    view = brain.view
    queries, labels = proposals(view, raw, y)
    base, c = proposals(view, x[:320, 0], t[:320])
    data = torch.cat([queries, base])
    cls = torch.cat([labels, c])
    del queries, base
    dev = cache(view, 0)
    key = view.appearance
    opt = torch.optim.AdamW([key.keys], lr=0.00065)
    original = key.keys.detach().clone()
    best, done = inventory_score(brain.inventory, validate(brain, dev))
    saved = deepcopy(key.state_dict())
    last = 0
    for it in range(1, 501):
        if done:
            break
        ids = torch.cat(
            [
                2 * 4 * torch.randint(COUNT, (36,)) + torch.randint(2, (36,)),
                torch.randint(len(cls), (48,)),
            ]
        )
        logits = key.classify(data[ids].float()).reshape(-1, 48, 4).amax(2)
        loss = F.cross_entropy(logits, cls[ids])
        loss += 0.15 * (F.normalize(key.keys, dim=-1) - original).square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("masked keys", it, end=" ")
            score, done = inventory_score(brain.inventory, validate(brain, dev))
            if score > best or done:
                saved, last, best = deepcopy(key.state_dict()), it, score
                torch.save(saved, OUT / "k21-keys.pt")
            if it - last >= 150:
                break
    key.load_state_dict(saved)
    return done


@torch.no_grad()
def calibration_set(net):
    train, y = signals(net, "train")
    rows = [train]
    raw, b = extra()
    for z in raw.split(8):
        _, _, h, v, _ = net.view.retrieve((z.float() / 255 - 0.55) * 3)
        rows.append(net.inventory.signals(h, v))
    truth = F.one_hot(b[:, :, 4].long(), 8).amax(1).reshape(-1, 2, 4).float()
    return torch.cat(rows), torch.cat([y, truth])


def calibrate(brain):
    x, y = calibration_set(brain)
    dev = signals(brain, "dev")
    m = brain.inventory
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    best, done = inventory_score(m, dev)
    saved = deepcopy(m.state_dict())
    last = 0
    for it in range(1, 501):
        if done:
            break
        ids = torch.randint(len(y), (64,))
        logit, n = m.decode(x[ids])
        loss = F.binary_cross_entropy_with_logits(logit, y[ids])
        loss += 0.5 * F.cross_entropy(n.flatten(0, 1), y[ids].sum(-1).long().flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("recovery", it, end=" ")
            score, done = inventory_score(m, dev)
            if score > best or done:
                best, last, saved = score, it, deepcopy(m.state_dict())
            if it - last >= 150:
                break
    m.load_state_dict(saved)
    return inventory_score(m, dev)[1]


def main():
    prepare()
    torch.manual_seed(103748)
    net = load(OUT / "k10.pt")
    net.brain.view.appearance = VisibleAttention()
    net.brain.load_state_dict(torch.load(OUT / "k19-brain.pt", weights_only=True))
    done = train_keys(net.brain)
    if not done:
        done = calibrate(net.brain)
    print("gate", done, flush=True)
    torch.save(net.brain.state_dict(), OUT / "k21-brain.pt")
    if done:
        net.act.attention.appearance = VisibleAttention()
        net.act.attention.load_state_dict(
            torch.load(OUT / "wrist-k20.pt", weights_only=True)
        )
        torch.save(net.state_dict(), OUT / "k21.pt")


if __name__ == "__main__":
    main()
