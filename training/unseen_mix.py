"""U37. Fit spatial alignment with separate procedural train and dev print sets."""

import argparse

import torch
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import OUT, prepare
from training.unseen_focus import Spatial, better, features, groups, score, source
from training.unseen_grip_data import DATA, MODELS


@torch.inference_mode()
def extract():
    prepare()
    path = DATA / "u35-synthetic-train.pt"
    if path.exists():
        raise FileExistsError(path)
    act = load(OUT / "k56.pt").act.core
    packs = []
    for frame, target in source(act, "synthetic-train"):
        packs.append(features(act, frame, target))
        if not len(packs) % 24:
            print(len(packs) * 4, "frames", flush=True)
    data = tuple(torch.cat(col) for col in zip(*packs, strict=True))
    assert len(data[0]) == 16 * 48 * 4
    torch.save(data, path)
    print(path, checksum(path), flush=True)


def fit():
    prepare()
    torch.manual_seed(94132017)
    dest = MODELS / "u37.pt"
    if dest.exists():
        raise FileExistsError(dest)
    syn = groups("synthetic-train")
    split = 13 * 48 * 4
    new = tuple(t[:split] for t in syn)
    test = tuple(t[split:] for t in syn)
    dev = groups("dev", "trio-dev")
    old = groups("train", "trio-train")
    a, b = score(None, dev, "base"), score(None, test, "new")
    sets = (old, new)
    ok = [((s[-1][:, :2].norm(dim=-1) <= 2.0).float()) for s in sets]
    net = Spatial()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0026)
    best = None
    last = 0
    for i in range(1, 951):
        n = 48 if i <= 150 else (72 if i <= 450 else 64)
        packs = []
        for batch, mask, size in zip(sets, ok, [128 - n, n], strict=True):
            ids = torch.multinomial(mask, size, replacement=True)
            packs.append([item[ids] for item in batch])
        z, q, initial, target = [torch.cat(it) for it in zip(*packs, strict=True)]
        pred = net(z, q, initial)
        err = F.smooth_l1_loss(pred, target, beta=0.42, reduction="none")
        loss = err[:, :2].mean() + 0.18 * err[:, 2:].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if i in (325, 625):
            opt.param_groups[0]["lr"] *= 0.5
        if not i % 25:
            cur, proc = score(net, dev, i), score(net, test, "new")
            valid = better(a, cur) and proc[0] < b[0] and proc[1] <= b[1]
            key = (not valid, 2 * proc[0] + cur[0], proc[2] + cur[2])
            if best is None or key < best:
                best, last = key, i
                torch.save(net.state_dict(), dest)
            if i - last >= 200:
                break
    net.load_state_dict(torch.load(dest, weights_only=True))
    passed = not best[0]
    print("chosen", last, best, checksum(dest), flush=True)
    score(net, dev, "dev")
    score(net, test, "held K53")
    for name in ("procedural", "neighbors"):
        held = groups(name)
        original = score(None, held, name)
        update = score(net, held, name)
        passed &= (
            better(original, update)
            if name == "neighbors"
            else update[0] <= original[0] and update[1] <= original[1]
        )
    print("passed", passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", action="store_true")
    if p.parse_args().fit:
        fit()
    else:
        extract()
