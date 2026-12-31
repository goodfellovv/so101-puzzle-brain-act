"""Discriminative training on imprecisely localized images. No acceptance logs."""

import argparse
from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.neural_priority import SITES


def lookup(model, camera):
    return model.act.attention if camera else model.brain.view


def body_class(y):
    return y[..., 4].long() * 6 + y[..., 2].long()


@torch.no_grad()
def cache(m, camera):
    x, y = dataset("dev")
    query, local, index = [], [], []
    for z in x[:, camera].split(8):
        frame = (z.float() / 255 - 0.55) * 3
        _, ix, h, _, _ = m.retrieve(frame)
        patch = m.appearance.query(frame, m.positions[ix] + 4 * h[:, :, 1:3])
        query.append(patch.half())
        local.append(h)
        index.append(ix)
    return torch.cat(query), torch.cat(local), torch.cat(index), y


@torch.no_grad()
def metric(m, data, camera, verbose=False):
    query, h, ix, y = data
    identities = torch.cat([m.appearance.classify(q.float()) for q in query.split(8)])
    evidence = (
        identities.flatten(2).log_softmax(-1).unflatten(-1, (8, 24)).logsumexp(-1)
    )
    att = ((h[:, :, :1] + 3 * evidence).transpose(1, 2) * 8).softmax(-1)
    xy = SITES[ix] + h[:, :, 1:3] * 0.008
    true = y[..., 4].long()
    pred = (att @ xy).gather(1, true[:, :, None].expand(-1, -1, 2))
    err = (pred - y[:, :, :2]).norm(dim=-1) * 1000
    rot = att @ h[:, :, 3:]
    angle = (
        (torch.atan2(rot[:, :, 1], rot[:, :, 0]).gather(1, true) - 4 * y[:, :, 3])
        .cos()
        .clamp(-1, 1)
        .acos()
        * 45
        / torch.pi
    )
    correct = (err < 3) & (angle < 10)
    hits = [int((correct & (true // 4 == k)).sum()) for k in (0, 1)]
    misses = int((err > 10).sum())
    nearest = torch.cdist(
        xy[:, :4], y[:, :, :2], compute_mode="donot_use_mm_for_euclid_dist"
    ).argmin(2)
    accuracy = evidence[:, :4].argmax(-1) == true.gather(1, nearest)
    complete = (evidence[:, :4].argmax(-1).sort(1).values == true.sort(1).values).all(
        -1
    )
    if verbose:
        print(
            "camera",
            camera,
            "ID",
            int(accuracy.sum()),
            "top4",
            int(complete.sum()),
            "poses",
            hits,
            "misses >10",
            misses,
            flush=True,
        )
    if camera:
        return (sum(hits) - misses * 3, min(hits), -misses), min(
            hits
        ) >= 502 and misses <= 5
    return (int(accuracy.sum() + complete.sum()), -misses), int(
        accuracy.sum()
    ) >= 1015 and int(complete.sum()) >= 247


def refine(m, camera):
    raw, labels = dataset("train")
    source = raw[:, camera]
    key = m.appearance
    dev = cache(m, camera)
    best, _ = metric(m, dev, camera, True)
    saved = deepcopy(key.state_dict())
    ref = key.keys.detach().clone()
    opt = torch.optim.AdamW([key.keys], lr=0.0016)
    last = 0
    for it in range(1, 601):
        ids = torch.randint(len(source), (18,))
        y = labels[ids]
        centers = (y[:, :, :2] - torch.tensor([0.02, -0.16])) / 0.002
        # Perturb the field centers and the channel gains independently.
        rgb = source[ids].float() / 255
        noisy = rgb * (1 + torch.randn(len(rgb), 3, 1, 1) * 0.025)
        coords = centers + torch.randn_like(centers) * (0.44 + 0.15 * camera)
        q = key.query((noisy - 0.55) * 3, coords)
        cls = body_class(y).flatten()
        logits = key.classify(q).reshape(-1, 48, 4)
        loss = F.cross_entropy(logits.amax(-1), cls)
        correct_pose = (y[:, :, 3].flatten() * (2 / torch.pi)).round().long() % 4
        selected = logits[torch.arange(len(cls)), cls]
        loss += 0.15 * F.cross_entropy(selected, correct_pose)
        loss += 0.18 * (F.normalize(key.keys, dim=-1) - ref).square().sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("keys", it, end=" ")
            score, ok = metric(m, dev, camera, True)
            if score > best:
                last, best, saved = it, score, deepcopy(key.state_dict())
            if ok or it - last >= 200:
                break
    key.load_state_dict(saved)
    return metric(m, dev, camera, True)[1]


@torch.no_grad()
def signals(net, split):
    x, y = dataset(split)
    bank = []
    for z in x[:, 0].split(8):
        _, _, h, v, _ = net.view.retrieve((z.float() / 255 - 0.55) * 3)
        bank.append(net.inventory.signals(h, v))
    true = F.one_hot(y[:, :, 4].long(), 8).amax(1).reshape(-1, 2, 4).float()
    return torch.cat(bank), true


@torch.no_grad()
def inventory_score(m, data):
    x, y = data
    scores, number = m.decode(x)
    ok = ((scores > 0) == y.bool()).all(-1) & (number.argmax(-1) == y.sum(-1))
    full = y.sum(-1) == 4
    a, b = int(ok.sum()), int(ok[full].sum())
    print(
        "inventory", a, "of", ok.numel(), "full", b, "of", int(full.sum()), flush=True
    )
    return (a + 2 * b, b), a >= 0.97 * ok.numel() and b >= 0.99 * int(full.sum())


def fit_inventory(net):
    m = net.inventory
    dev = signals(net, "dev")
    best, done = inventory_score(m, dev)
    if done:
        return True
    train, y = signals(net, "train")
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    saved = deepcopy(m.state_dict())
    last = 0
    for it in range(1, 601):
        ids = torch.randint(len(y), (64,))
        truth = y[ids]
        logits, num = m.decode(train[ids])
        loss = F.binary_cross_entropy_with_logits(logits, truth)
        loss += F.cross_entropy(num.flatten(0, 1), truth.sum(-1).long().flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("head", it, end=" ")
            score, done = inventory_score(m, dev)
            if score > best or done:
                last, best, saved = it, score, deepcopy(m.state_dict())
            if done or it - last >= 200:
                break
    m.load_state_dict(saved)
    return inventory_score(m, dev)[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, choices=(0, 1), required=True)
    camera = parser.parse_args().camera
    prepare()
    torch.manual_seed(643781 + camera)
    net = load(OUT / "k10.pt")
    module = lookup(net, camera)
    gate = refine(module, camera)
    torch.save(module.state_dict(), OUT / f"candidate-view-{camera}.pt")
    if camera == 0:
        gate = fit_inventory(net.brain)
        if gate:
            torch.save(net.state_dict(), OUT / "k15.pt")
    elif gate:
        torch.save(module.state_dict(), OUT / "wrist-k15.pt")
    print("gate", camera, gate, flush=True)


if __name__ == "__main__":
    main()
