"""Offline U179/U180. Estimate attention support from training pictures only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.detail import FragmentHead
from brain_act.fragment import FragmentReadout
from evaluate import checksum
from pixel_layout import sample
from reference_policy import load
from training.kit_data import prepare
from training.trio_projection import encode, rows
from training.unseen_coherence import reference
from training.unseen_consider_check import labels, render
from training.unseen_grip_data import DATA, MODELS
from training.unseen_set_check import CONFIG
from training.unseen_similar import TRAIN, config
from training.unseen_texture import read


def fields(original):
    rotated = original.reshape(4, 15, 5, 81, 2)
    zero = rotated[:, :, :1]
    diag = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]]) * 1.3
    axis = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]) * 2.25
    scale = torch.cat([original * 0.93, original * 1.07], 1)
    return [(zero + offset[:, None, :]).flatten(1, 2) for offset in (diag, axis)] + [
        scale
    ]


def wider_field(old):
    offsets = torch.tensor(
        [
            [4.25, 0],
            [-4.25, 0],
            [0, 4.25],
            [0, -4.25],
            [2.25, 2.25],
            [-2.25, 2.25],
            [2.25, -2.25],
            [-2.25, -2.25],
        ]
    )
    points = old.reshape(4, 15, 5, 81, 2)[:, :, :1]
    return (points + offsets[:, None, :]).flatten(1, 2)


def select_field(stats):
    n, m, f, _ = stats[0]
    choices = [
        j
        for j in range(1, len(stats))
        if all(stats[j, :3] <= np.array([0.90 * n, m, f + 1]))
    ]
    return min(choices, key=lambda j: tuple(stats[j, :3]), default=None)


def predict(head, h, a):
    logits, n = head(h, a)
    return torch.cat([(logits[:, 2] > 0).long(), n[:, 2].argmax(1, True)], 1)


def truth(seed, i, peaks):
    # This function is called after all neural predictions.
    ids = labels(seed, i)
    presence = np.isin(np.arange(4), ids)
    xy = (sample(seed, i)[0] - [0.02, -0.16]) / 0.002
    near = np.linalg.norm(xy[:, None, :] - peaks[None], axis=-1).min(-1)
    return np.r_[presence, int(presence.sum())], near[ids < 4].max(initial=0.0)


def results(records, verbose=False):
    a = np.concatenate(records)
    y = a[:, :5]
    answers = a[:, 6:].reshape(len(a), -1, 5)
    wrong = (answers != y[:, None]).any(-1)
    full = y[:, 4] == 4
    stats = []
    for j in range(answers.shape[1]):
        stats.append(
            [
                int(wrong[:, j].sum()),
                int(wrong[full, j].sum()),
                int((answers[~full, j, 4] == 4).sum()),
                int(wrong[y[:, 4] == 0, j].sum()),
            ]
        )
    if verbose:
        print("errors, full errors, false full, empty errors", stats)
        for radius in (2, 4, 8):
            far = a[:, 5] > radius
            print(
                "focus farther than",
                radius,
                "scenes",
                int(far.sum()),
                "errors",
                wrong[far].sum(0).tolist(),
            )
    print(len(a), "scenes, errors", wrong.sum(0).tolist(), flush=True)
    return np.array(stats), answers


def make():
    # The projections and the inventory readout predate the island collection.
    brain = load(MODELS / "u22.pt").brain
    head = FragmentHead()
    head.load_state_dict(brain.inventory.state_dict())
    head.fragment = FragmentReadout()
    head.fragment.load_state_dict(read(MODELS / "u132.pt"))
    return brain, head.eval(), read(MODELS / "u58-package.pt")["projections"][0]


@torch.inference_mode()
def compare(cfg, dev, wide=False):
    prepare()
    brain, head, project = make()
    view = brain.view
    old = view.field
    trial = 189 if wide else 179
    path = MODELS / f"u{trial}.pt"
    fname = DATA / f"u{trial + int(dev)}.npy"
    options = fields(old)
    if wide:
        base = read(MODELS / "u179.pt")
        assert torch.equal(base, torch.cat([old, options[1]], 1))
        options = [wider_field(old)]
        old = base
    assert not fname.exists()
    if dev:
        selected = read(path)
        assert any(torch.equal(selected, torch.cat([old, k], 1)) for k in options)
        extra = [selected[:, old.shape[1] :]]
    else:
        assert not path.exists()
        extra = options
    records = []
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
                view.field = old
                _, ix, h, a, _ = view.retrieve(norm)
                attention = view.positions[ix] + 4 * h[:, :, 1:3]
                responses = [predict(head, h, a)]
                for field in extra:
                    view.field = field
                    more = view.refine(norm, attention)
                    evidence = view.merge(a, torch.maximum(a[:, :4], more))
                    responses.append(predict(head, h, evidence))
                    if k == 0 and start % 100 == 0:
                        view.field = torch.cat([old, field], 1)
                        combined = view.merge(a, view.refine(norm, attention))
                        torch.testing.assert_close(evidence, combined)
                        assert torch.equal(responses[-1], predict(head, h, combined))
                ref = [
                    truth(cfg["seed"], start + k * 2 + j, peaks)
                    for j, peaks in enumerate(attention[:, :4].numpy())
                ]
                targets, distance = zip(*ref, strict=True)
                records.append(
                    np.column_stack([np.stack(targets), distance, *responses])
                )
        np.save(fname.with_suffix(".tmp.npy"), np.concatenate(records))
        stats, preds = results(records, g + 1 == cfg["groups"])
        if not dev and not wide and g == 1 and np.all(preds == preds[:, :1]):
            print("no changed answers, passed False", flush=True)
            return
    fname.with_suffix(".tmp.npy").rename(fname)
    n, m, f, e = stats[0]
    if wide:
        if not dev:
            assert (n, m, f, e) == (34, 14, 1, 0)
        passed = all(stats[1] <= np.array([0.90 * n, m, f, e]))
        if passed and not dev:
            torch.save(torch.cat([old, extra[0]], 1), path)
            print("selected", 1, checksum(path))
    elif dev:
        assert (n, m, f, e) == (77, 24, 4, 1)
        passed = all(stats[1] <= np.array([0.95 * n, m, f, e]))
    else:
        winner = select_field(stats)
        passed = winner is not None
        if passed:
            torch.save(torch.cat([old, extra[winner - 1]], 1), path)
            print("selected", winner, checksum(path))
    print("passed", bool(passed), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["render", "compare"])
    p.add_argument("--dev", action="store_true")
    p.add_argument("--wide", action="store_true")
    args = p.parse_args()
    settings = (CONFIG if args.dev else config(TRAIN)).copy()
    settings.update(
        groups=8 if args.dev else 6,
        dest=Path("outputs/unseen/u180" if args.dev else "outputs/unseen/u179"),
    )
    if args.wide and args.dev:
        settings.update(
            groups=6, seed=19227436, first=4010142, dest=Path("outputs/unseen/u190")
        )
    if args.task == "render":
        render(**settings)
    else:
        compare(settings, args.dev, args.wide)
