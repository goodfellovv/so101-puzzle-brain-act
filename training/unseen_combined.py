"""Combine independently frozen set supervision and wrist visibility in the policy."""

import argparse
from pathlib import Path

import numpy as np
import torch

from brain_act.availability import AnyVisible, Visibility
from brain_act.fragment import FragmentReadout
from brain_act.neural import text_input
from evaluate import checksum
from library_scene import COMMANDS
from reference_policy import build
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from unseen_catalogue import compile_cards

BASE = "a728b83133e1ced6a627422e3226b0e523fc999b598674d621942e50c766c368"
LAYERS = {
    "approval": (
        "u135",
        "7cdd7a8aac66a35087183e167f2f779f99400db7013e68db63f886ccbb4b814c",
    ),
    "fragment": (
        "u132",
        "f1724bdb02978e251847b948a3f90e7c220297202d5c3a4cf789b33b79439edb",
    ),
}
SOURCE = MODELS / "u126-package.pt"


def seal(layers, path):
    if path.exists():
        raise FileExistsError(path)
    if checksum(SOURCE) != BASE:
        raise ValueError("Parent package changed")
    if ("visibility" in layers) != ("approval" in layers):
        raise ValueError("Incomplete wrist confirmation module")
    bundle = read(SOURCE)
    for layer in layers:
        key, digest = LAYERS[layer]
        src = MODELS / (key + ".pt")
        if checksum(src) != digest:
            raise ValueError("Layer changed " + key)
        bundle["core"][layer] = read(src)
        if key == "u134c":
            bundle["core"]["whole_set"] = True
    torch.save(bundle, path)
    print("sealed", path, checksum(path), "using", layers, flush=True)


def identical(x, y):
    torch.testing.assert_close(x, y, rtol=0, atol=0)


@torch.inference_mode()
def verify(path):
    fresh = read(path)
    base = read(SOURCE)
    new = fresh["core"].keys() - base["core"].keys()
    for k, data in base["core"].items():
        identical(fresh["core"][k], data)
    for k in ("side", "projections"):
        identical(fresh[k], base[k])
    cards = [
        (Path("data/unseen", k + ".zip"), Path("experiments/unseen/cards", k + ".json"))
        for k in ("birds", "ocean")
    ]
    before = build(compile_cards(base, cards))
    after = build(compile_cards(fresh, cards))
    if "visibility" not in new:
        identical(before.act.state_dict(), after.act.state_dict())
    if "fragment" not in new:
        identical(before.brain.state_dict(), after.brain.state_dict())
    print("all old weights identical", flush=True)
    activation = []
    if "visibility" in new:
        check = AnyVisible() if "whole_set" in new else Visibility()
        check.load_state_dict(read(MODELS / (LAYERS["visibility"][0] + ".pt")))

        def verify_presence(m, args, output):
            identical(check(args[0]), output)
            activation.append(len(args[0]))

        after.act.attention.visibility.register_forward_hook(verify_presence)
    membership = None
    if "fragment" in new:
        membership = FragmentReadout()
        membership.load_state_dict(read(MODELS / "u132.pt"))
    n = 0
    for name in ("", "trio-", "blind-"):
        signals, _ = read(DATA / f"u20-{name}dev-0.pt")
        for t in signals[:40].float().split(4):
            pred, number = before.brain.inventory.decode(t)
            if membership is not None:
                pred = membership(t, pred)
                number = before.brain.inventory.count(pred.sigmoid().sort(-1).values)
            identical(after.brain.inventory.decode(t), (pred, number))
            n += len(t)
    print(n, "inventory calls matched", flush=True)
    assert n == 120
    # Hold the brain (and its goals) identical for the actuator comparison.
    before.brain = after.brain
    q = torch.tensor(np.load("data/closed/attention.npy", mmap_mode="r")[698:758, 7:13])
    a, b = before.initial(), after.initial()
    gen = torch.Generator().manual_seed(2536073147)
    calls = []

    def record(module, args, outputs):
        calls.append(step)

    after.act.attention.vote.register_forward_hook(record)
    for step in range(60):
        pictures = torch.randint(
            5, 250, (2, 240, 320, 3), dtype=torch.uint8, generator=gen
        )
        sensors = (
            text_input(COMMANDS[0]),
            pictures[0],
            pictures[1],
            q[step : step + 1],
        )
        x, y, z, a = before(*sensors, a)
        e, f, u, b = after(*sensors, b)
        identical((e, f), (x, y))
        assert u.shape == (1, 6) and u.isfinite().all()
        if step < 54 or "visibility" not in new:
            identical(z, u)
    print(
        "wrist calls",
        calls,
        "visibility",
        activation,
        "commands matched before query",
        54,
        flush=True,
    )
    assert calls == [54] and activation == ([4] if "visibility" in new else [])
    print("verified", checksum(path), flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--layers", nargs="+", choices=sorted(LAYERS))
    p.add_argument("--output", type=Path, default=MODELS / "u137-package.pt")
    p.add_argument("--package-only", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    cfg = p.parse_args()
    if not cfg.verify_only:
        if not cfg.layers:
            p.error("specify layers")
        seal(cfg.layers, cfg.output)
    if not cfg.package_only:
        verify(cfg.output)
