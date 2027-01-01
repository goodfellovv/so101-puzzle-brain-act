"""U200/201. Compare neural scale fusion to both visual fields on the same RGB."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.evidence_pool import EvidencePool
from evaluate import checksum
from training.kit_data import prepare
from training.trio_projection import encode, rows
from training.unseen_coherence import reference
from training.unseen_consider_check import labels, render
from training.unseen_grip_data import DATA, MODELS
from training.unseen_set_check import CONFIG
from training.unseen_similar import TRAIN, config
from training.unseen_span import make, wider_field
from training.unseen_texture import read

TRAINING = dict(config(TRAIN), groups=6, dest=Path("outputs/unseen/u179"))
FRESH = dict(
    CONFIG, seed=19227436, first=4010142, groups=6, dest=Path("outputs/unseen/u201")
)
MODEL = MODELS / "u200.pt"


def metrics(answers, truth):
    n = truth.sum(1)
    wrong = (answers[:, :4] != truth).any(1) | (answers[:, 4] != n)
    return tuple(
        int(k.sum())
        for k in (
            wrong,
            wrong & (n == 4),
            (n != 4) & (answers[:, 4] == 4),
            wrong & (n == 0),
        )
    )


def count(head, logits):
    return head.count(logits.sigmoid().sort(-1).values)


@torch.no_grad()
def response(head, logits):
    return torch.cat([(logits > 0).long(), count(head, logits).argmax(-1, True)], -1)


@torch.inference_mode()
def extract(brain, head, project, cfg):
    view = brain.view
    extra = wider_field(view.field)
    narrow = read(MODELS / "u179.pt")
    rows_out = []
    for g in range(cfg["groups"]):
        images = reference(cfg["first"] + g, cfg["painter"])
        view.appearance.keys[48:].copy_(encode(F.linear(rows(images), project)))
        for start in range(100 * g, 100 * g + 100, 20):
            pics = torch.from_numpy(
                np.load(cfg["dest"] / f"views-{start:04d}.npy", mmap_mode="c")
            )
            for k, frame in enumerate(pics.split(2)):
                top = frame.permute(0, 3, 1, 2).float() / 255
                grid, white, _ = brain.adapt.grid(
                    top, brain.adapt.initial().expand(len(frame), -1)
                )
                rgb = brain.adapt.sample(top, grid, white)
                norm = (view.fuse(rgb[:, None].expand(-1, 2, -1, -1, -1)) - 0.55) * 3
                view.field = narrow
                _, ix, h, a, _ = view.retrieve(norm)
                attention = view.positions[ix] + 4 * h[:, :, 1:3]
                view.field = extra
                more = view.refine(norm, attention)
                b = view.merge(a, torch.maximum(a[:, :4], more))
                scores = torch.stack(
                    [head(h, detail)[0][:, 2] for detail in (a, b)], -1
                )
                y = np.stack(
                    [
                        np.isin(np.arange(4), labels(cfg["seed"], start + k * 2 + j))
                        for j in range(len(frame))
                    ]
                )
                rows_out.append((scores, torch.from_numpy(y)))
        print("groups collected", g + 1, flush=True)
    return tuple(torch.cat(x) for x in zip(*rows_out, strict=True))


def collect(dev):
    prepare()
    brain, head, project = make()
    dest = DATA / ("u201.pt" if dev else "u200.pt")
    assert not dest.exists()
    if dev:
        assert MODEL.is_file()
        print("frozen", checksum(MODEL), flush=True)
    x, y = extract(brain, head, project, FRESH if dev else TRAINING)
    assert x.shape == (600, 4, 2) and y.shape == (600, 4) and x.isfinite().all()
    pairs = [response(head, l) for l in x.unbind(-1)]
    a, b = [metrics(p, y) for p in pairs]
    print("narrow", a, "wide", b, flush=True)
    if not dev:
        reference_values = np.load(DATA / "u189.npy")
        assert (a, b) == ((34, 14, 1, 0), (15, 4, 0, 1))
        np.testing.assert_array_equal(reference_values[:, :4], y.numpy())
        np.testing.assert_array_equal(
            reference_values[:, 6:], torch.cat(pairs, 1).numpy()
        )
    torch.save((x, y), dest)
    print("data", checksum(dest), flush=True)
    if dev:
        net = EvidencePool()
        net.load_state_dict(read(MODEL))
        with torch.no_grad():
            combined = metrics(response(head, net(x)), y)
        target = (0.9 * a[0], *a[1:])
        ok = all(u <= v for u, v in zip(combined, target, strict=True))
        print("pooled", combined, "passed", ok, flush=True)


def fit():
    prepare()
    assert not MODEL.exists()
    torch.manual_seed(312914)
    _, head, _ = make()
    head.requires_grad_(False)
    x, y = read(DATA / "u200.pt")
    target = y.float()
    n = y.sum(-1)
    net = EvidencePool()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.024)
    best, last = None, 0
    for step in range(1, 401):
        optimizer.zero_grad()
        out = net(x)
        per_piece = F.binary_cross_entropy_with_logits(
            out, target, reduction="none"
        ).mean(-1)
        per_count = F.cross_entropy(count(head, out), n, reduction="none")
        loss = ((per_piece + 0.18 * per_count) * (1 + 3 * (n == 0))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if step % 10:
            continue
        with torch.no_grad():
            scores = metrics(response(head, net(x)), y)
        key = tuple(max(0, a - b) for a, b in zip(scores, (23, 9, 1, 0), strict=True))
        print(step, scores, flush=True)
        if not any(key):
            torch.save(net.state_dict(), MODEL)
            print("selected", step, checksum(MODEL), "passed True", flush=True)
            return
        rank = (sum(key), sum(scores))
        if best is None or rank < best:
            last, best = step, rank
        elif step - last >= 100:
            break
    print("best step", last, best, "passed False", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["collect", "fit", "render", "validate"])
    args = p.parse_args()
    if args.task == "fit":
        fit()
    elif args.task == "render":
        prepare()
        assert MODEL.is_file()
        render(**FRESH)
    else:
        collect(args.task == "validate")
