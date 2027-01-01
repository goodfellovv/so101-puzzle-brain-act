"""Frozen inventory comparison on earlier inputs and fresh procedural twins."""

import argparse
from pathlib import Path

import torch

from brain_act.detail import ContrastHead
from brain_act.membership import Membership
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_consider_check import extract, render
from training.unseen_grip_data import DATA, MODELS
from training.unseen_pairs_review import painted
from training.unseen_texture import read

FROZEN = "4919bf4afb57c35895662b7cd97be9b4e1192cab5717ae7f3e34382c5fb71295"
FRESH = {
    "seed": 61581097,
    "first": 711746,
    "groups": 8,
    "dest": Path("outputs/unseen/u123"),
    "painter": painted,
}


@torch.inference_mode()
def check(fresh):
    prepare()
    assert checksum(MODELS / "u117.pt") == FROZEN
    head = ContrastHead()
    head.load_state_dict(read(MODELS / "u20.pt"))
    new = Membership()
    new.load_state_dict(read(MODELS / "u117.pt"))
    name, groups = ("u123", FRESH["groups"]) if fresh else ("u91", 12)
    failures = []
    for group in range(groups):
        x, b, y = read(DATA / f"{name}-{group:02d}.pt")
        both = []
        for logits in (b, new(x, b)):
            p = logits[:, 2, :]
            count = head.count(p.sigmoid().sort(-1).values).argmax(-1)
            truth = y.sum(1)
            miss = (y & (p <= 0)).any(1)
            wrong = ((p > 0) != y).any(1) | (truth != count)
            both.append(
                torch.stack(
                    [
                        wrong,
                        (count == 4) & (truth < 4),
                        wrong & (truth == 0),
                        miss,
                        wrong & (truth == 4),
                    ],
                    1,
                )
            )
        failures.append(torch.stack(both, 1))
    errors = torch.cat(failures)
    assert errors.shape == (100 * groups, 2, 5)
    for k in range(5):
        print(k, "errors", errors[k::5, :, 0].sum(0).tolist())
    a, b = errors.sum(0)
    print(
        "errors, false full, empty errors, missing, full errors",
        a.tolist(),
        b.tolist(),
        flush=True,
    )
    if fresh:
        ok = b[0] <= 0.95 * a[0] and b[1] <= a[1] and b[4] <= a[4]
    else:
        assert a[:4].tolist() == [67, 6, 3, 44]
        ok = b[0] <= 0.90 * a[0] and b[1] <= a[1] and b[2] <= a[2] and b[3] <= a[3] + 2
    print("passed", bool(ok), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["replay", "render", "independent"])
    job = p.parse_args().task
    if job == "render":
        render(**FRESH)
    elif job == "independent":
        extract(**FRESH, name="u123")
        check(True)
    else:
        check(False)
