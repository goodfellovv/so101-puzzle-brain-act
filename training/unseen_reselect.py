"""Install only the frozen comparison head and verify registration and live inference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from brain_act.comparison import ComparativeView
from brain_act.neural import text_input
from evaluate import checksum
from library_scene import COMMANDS
from reference_policy import build
from training.kit_data import prepare
from training.unseen_comparison_check import FROZEN
from training.unseen_grip_data import MODELS
from training.unseen_texture import read
from unseen_catalogue import compile_cards

BASE = "8e2a7020fe60786198e57a5aa8d531a13b59f53b728f05ee37151a1c367df07f"


@torch.inference_mode()
def run(only):
    prepare()
    source = MODELS / "u99-package.pt"
    head = MODELS / "u109.pt"
    assert checksum(source) == BASE and checksum(head) == FROZEN
    path = MODELS / "u120-package.pt"
    if path.exists():
        raise FileExistsError(path)
    package = read(source)
    package["core"]["comparison"] = read(head)
    torch.save(package, path)
    print("sealed", checksum(path), flush=True)
    if only:
        return
    cards = [
        (
            Path("data/unseen", label + ".zip"),
            Path("experiments/unseen/cards", label + ".json"),
        )
        for label in ("birds", "ocean")
    ]
    old = build(compile_cards(read(source), cards))
    net = build(compile_cards(read(path), cards))
    assert isinstance(net.act.attention, ComparativeView)
    assert net.act.memory.size(0) == 4
    torch.testing.assert_close(
        net.brain.state_dict(), old.brain.state_dict(), rtol=0, atol=0
    )
    generator = torch.Generator().manual_seed(2536073147)
    a, b = old.initial(), net.initial()
    q = torch.tensor(np.load("data/closed/attention.npy", mmap_mode="r")[698:758, 7:13])
    calls = []

    def record(module, args, outputs):
        calls.append(step)

    hook = net.act.attention.vote.register_forward_hook(record)
    try:
        for step in range(60):
            rgb = torch.randint(
                5, 250, (2, 240, 320, 3), dtype=torch.uint8, generator=generator
            )
            data = (text_input(COMMANDS[0]), rgb[0], rgb[1], q[step : step + 1])
            x, y, z, a = old(*data, a)
            e, f, u, b = net(*data, b)
            assert torch.equal(e, x) and torch.equal(f, y)
            assert u.shape == (1, 6) and u.isfinite().all()
            if step < 54:
                assert torch.equal(z, u)
    finally:
        hook.remove()
    print(
        "matched brain calls",
        len(q),
        "commands before retrieval",
        54,
        "wrist comparisons",
        calls,
        flush=True,
    )
    assert calls == [54]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--package-only", action="store_true")
    run(p.parse_args().package_only)
