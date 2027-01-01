"""Ambiguous wrist images for independent development. No acceptance artwork."""

import argparse
from pathlib import Path

import numpy as np
import torch

from training.unseen_coherence import batches, render
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

DEV = (7372140, 6619515, 8, "u108")
TRAIN = (4018881, 6757130, 18, "u108train")


def painter(seed, face, side):
    from training.trio_sources import art

    rng = np.random.default_rng([seed, face, 17])
    raw = art(seed, face, side)
    pattern = raw[int(rng.integers(4))]
    shared = np.stack([np.rot90(pattern, int(k)) for k in rng.integers(4, size=4)])
    amount = rng.uniform(0.20, 0.7)
    return (raw * amount + shared * (1 - amount)).astype(np.uint8)


def prepare_actor():
    from reference_policy import build
    from training.kit_data import prepare
    from unseen_setup import install

    prepare()
    # The third memory slot is overwritten by batches before every observation.
    root = Path("data/library")
    return build(
        install(
            read(MODELS / "u99-package.pt"),
            root / "vegetables.zip",
            Path("experiments/library/cards/vegetables.json"),
        )
    ).act


def inspect(act, zoom, views, target):
    """Retain four learned peaks and the unmodified selection for every part."""
    from torch.nn import functional as F

    from training.neural_priority import SITES

    a, b, c = views.float().permute(0, 1, 4, 2, 3).unbind(1)
    v = act.attention
    grid, color, _ = act.adapt.grid(a / 255, act.adapt.initial().expand(len(a), -1))
    pair = torch.stack([act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1)
    frame = (v.fuse(pair) - 0.55) * 3
    attention, ix, h, identity, _ = v.retrieve(frame)
    att = attention[:, -4:]
    query = v.positions[ix] + 4 * h[:, :, 1:3]
    coords = SITES[ix] + h[:, :, 1:3] * 0.008
    base = torch.cat([query, h[:, :, 3:]], -1)
    features = torch.cat([att @ base, base[:, :4]], 1)
    grid = (act.window + features[:, :, :2].reshape(-1, 1, 1, 2) - 79.5) / 80
    patch = F.grid_sample(frame.repeat_interleave(8, 0), grid, align_corners=False)
    detail = act.focus(patch, features.flatten(0, 1)).reshape(len(a), 8, 4)
    where = torch.cat([att @ coords, coords[:, :4]], 1) + detail[:, :, :2] * 0.004
    theta = torch.atan2(detail[:, :, 3], detail[:, :, 2])
    ids = target[:, :, 4].long().argsort(1)
    truth = target[torch.arange(len(a))[:, None], ids]
    assert torch.equal(truth[:, :, 4].long(), torch.arange(8, 12).expand(len(a), -1))
    dist = torch.cdist(truth[:, :, :2], where) * 1000
    dyaw = (
        (theta[:, None, :] - 4 * truth[:, :, 3:4]).cos().clamp(-1, 1).acos()
        * 45
        / torch.pi
    )
    before = torch.cdist(truth[:, :, :2], coords) * 1000
    fine = zoom.refine(frame, query)
    return {
        "dist": dist,
        "dyaw": dyaw,
        "nearest": before.amin(-1),
        "free": truth[:, :, 5] == 0,
        "evidence": identity[:, :4, -4:],
        "fine": fine[:, :, -4:],
        "heat": h[:, :4],
        "prior": att[:, :, :4],
        "prior_score": att.amax(-1),
        "similarity": torch.cdist(att @ query, query[:, :4]),
    }


def describe(items):
    free = items["free"]
    d = items["dist"][:, :, :4].diagonal(dim1=1, dim2=2)
    a = items["dyaw"][:, :, :4].diagonal(dim1=1, dim2=2)
    errors = free & (d > 10)
    can_select = errors & (items["nearest"] <= 6)
    can_see = errors & (items["dist"][:, :, 4:].amin(-1) <= 6)
    print(
        "free",
        int(free.sum()),
        "miss",
        int((free & ((d >= 3) | (a >= 10))).sum()),
        "gross",
        int(errors.sum()),
        "reachable",
        int(can_select.sum()),
        "four",
        int(can_see.sum()),
        flush=True,
    )
    return int(errors.sum()) >= 10 and int(can_select.sum()) >= 0.6 * int(errors.sum())


@torch.inference_mode()
def collect(config, artwork=painter):
    from brain_act.detail import DetailView

    act = prepare_actor()
    zoom = DetailView(3)
    zoom.appearance = act.attention.appearance
    zoom.register_buffer("field", read(MODELS / "u99-package.pt")["core"]["field"])
    all_items = []
    for frames, labels in batches(act, config, artwork):
        all_items.append(inspect(act, zoom, frames, labels))
        if len(all_items) % 24 == 0:
            print(2 * len(all_items), "images", flush=True)
    data = {k: torch.cat([row[k] for row in all_items]) for k in all_items[0]}
    assert int(data["free"].sum()) == config[2] * 120
    result = describe(data)
    torch.save(data, DATA / f"{config[-1]}.pt")
    print("criterion", result, flush=True)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("render", "read"))
    p.add_argument("--train", action="store_true")
    args = p.parse_args()
    return args.task, TRAIN if args.train else DEV


if __name__ == "__main__":
    task, config = arguments()
    if task == "render":
        render(config, painter, train=config == TRAIN)
    else:
        collect(config)
