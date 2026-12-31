"""Learn when none of the known cube identities explains a proposal."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.kit import load
from library_scene import ROOT, LibrarySim
from training.closed_mount import RandomMount
from training.kit_data import OUT, prepare
from training.kit_occluded_fit import calibration_set
from training.kit_refine import signals
from training.kit_unseen import scene, substitute

CACHE = ROOT / "reject.pt"


@torch.no_grad()
def novel(brain, seed, art, size):
    bank = torch.empty(size, 28, 8, 6)
    labels = torch.zeros(size, 2, 4)
    for k in range(2):
        env = LibrarySim()
        rig = RandomMount(env)
        try:
            for i in range(k, size, 2):
                if i % 32 == k:
                    substitute(env, 1 - k, art + i // 32)
                top, _, truth = scene(env, rig, i, seed)
                grid, color, _ = brain.adapt.grid(top, brain.adapt.initial())
                rgb = brain.adapt.sample(top, grid, color)
                _, _, vision, identity, _ = brain.view(
                    rgb[:, None].expand(-1, 2, -1, -1, -1)
                )
                bank[i] = brain.inventory.signals(vision, identity)[0]
                labels[i, k, truth] = 1
                if i % 128 == 126 + k:
                    print(
                        "novel", seed, "target kit", k, "scenes", i // 2 + 1, flush=True
                    )
        finally:
            env.close()
    return bank, labels


def collect():
    prepare()
    b = load(OUT / "k22.pt").brain
    new = novel(b, 8439167, 230064, 512)
    dev = novel(b, 6341029, 870064, 128)
    x, y = calibration_set(b)
    v, t = signals(b, "dev")
    torch.save((x, y, v, t, *new, *dev), CACHE)
    print(
        "known and novel train/dev",
        len(x),
        len(v),
        len(new[0]),
        len(dev[0]),
        flush=True,
    )


@torch.no_grad()
def quality(head, known, unseen):
    def predict(data):
        x, y = data
        chunks = [head.decode(z) for z in x.split(16)]
        p, n = (torch.cat(v) for v in zip(*chunks, strict=True))
        good = ((p > 0) == y.bool()).all(-1) & (n.argmax(-1) == y.sum(-1))
        return p > 0, n.argmax(-1), y.bool(), good

    _, _, truth, ok = predict(known)
    total, full = int(ok.sum()), int(ok[truth.all(-1)].sum())
    p, n, y, good = predict(unseen)
    i = torch.arange(len(y))
    j = i % 2
    exact = int(good[i, j].sum())
    extra = int((p[i, j] & ~y[i, j]).any(-1).sum())
    false_full = int((n[i, j] == 4).sum())
    print(
        "K01",
        total,
        full,
        "novel exact/extra/full",
        exact,
        extra,
        false_full,
        flush=True,
    )
    miss = (
        max(497 - total, 0)
        + max(101 - full, 0) * 5
        + max(116 - exact, 0)
        + max(extra - 6, 0)
        + max(false_full - 2, 0)
    )
    return (-miss, total + full + exact - extra), miss == 0


def fit():
    prepare()
    torch.manual_seed(502747)
    net = load(OUT / "k22.pt")
    head = net.brain.inventory
    x, y, v, t, a, b, c, d = torch.load(CACHE, weights_only=True)
    dev = ((v, t), (c, d))
    with torch.no_grad():
        target = torch.cat([head.decode(z)[0] for z in x.split(16)])
    opt = torch.optim.AdamW(head.parameters(), lr=0.0025)
    best, done = quality(head, *dev)
    last = 0
    for it in range(1, 801):
        ids = torch.randint(len(y), (64,))
        ids2 = torch.randint(len(b), (32,))
        logits, num = head.decode(torch.cat([x[ids], a[ids2]]))
        truth = torch.cat([y[ids], b[ids2]])
        loss = F.binary_cross_entropy_with_logits(
            logits, truth, pos_weight=torch.tensor(1.7)
        )
        loss += 0.48 * F.cross_entropy(
            num.flatten(0, 1), truth.sum(-1).long().flatten()
        )
        loss += 0.018 * F.smooth_l1_loss(logits[: len(ids)], target[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            print("step", it, end=" ")
            score, done = quality(head, *dev)
            if score > best or done:
                best, last = score, it
                torch.save(head.state_dict(), OUT / "k28-head.pt")
            if done or it - last >= 200:
                break
    if done:
        torch.save(net.state_dict(), OUT / "k28.pt")
    print("gate", done, "best update", last)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["collect", "fit"])
    if cli.parse_args().command == "collect":
        collect()
    else:
        fit()
