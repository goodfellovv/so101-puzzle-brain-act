"""Simulate decisions using stochastic evidence and the network's own choice history."""

from pathlib import Path

import torch
from torch.nn import functional as F

from brain_act.kit import PartialValue

MODELS = Path("checkpoints/unseen")
KINDS = ("normal", "delays", "bumped", "blocked")


def create(variant=None):
    net = PartialValue()
    if variant:
        w = torch.load(MODELS / f"{variant}.pt", weights_only=True, mmap=True)
    else:
        whole = torch.load(MODELS / "u99-package.pt", weights_only=True, mmap=True)
        weights = whole["core"]["base"]
        w = {
            k.removeprefix("brain.outcome."): v
            for k, v in weights.items()
            if k.startswith("brain.outcome.")
        }
    net.load_state_dict(w)
    return net.eval()


def setup(n, kind, rng):
    # Every example uses a different set and order of available pieces.
    order = torch.rand(n, 4, generator=rng).argsort(1)
    count = torch.randint(5, (n, 1), generator=rng)
    if kind == "blocked":
        count = torch.randint(2, 5, (n, 1), generator=rng)
    elif kind == "bumped":
        count = torch.randint(1, 5, (n, 1), generator=rng)
    present = order < count
    first = (order == 0).float() * present
    visible = (present.float() + torch.randn(n, 4, generator=rng) * 0.065).clamp(0, 1)
    blocked = torch.zeros_like(present)
    free_after = torch.zeros(n, 4, dtype=torch.long)
    if kind == "blocked":
        blocks = torch.randint(1, 3, (n, 1), generator=rng)
        priority = (
            (torch.rand(n, 4, generator=rng) + present)
            .argsort(1, descending=True)
            .argsort(1)
        )
        blocked = present & (priority < blocks)
    if kind == "delays":
        free_after = torch.randint(3, (n, 4), generator=rng)
    return present, visible, first, blocked, free_after


@torch.inference_mode()
def measure(net, n=2048, seed=280734):
    report = {}
    for ix, kind in enumerate(KINDS):
        rng = torch.Generator().manual_seed(seed + ix)
        present, visible, first, blocked, delay = setup(n, kind, rng)
        active = torch.ones(n, dtype=torch.bool)
        invalid = torch.zeros_like(active)
        placed = torch.zeros_like(present)
        prev = torch.zeros(n, 4)
        counts = torch.zeros(n, 4, dtype=torch.long)
        h = torch.zeros(n, 4, 12)
        elapsed = torch.zeros(n, dtype=torch.long)
        correct_first = 0
        for t in range(16):
            quality = (placed.float() + torch.randn(n, 4, generator=rng) * 0.09).clamp(
                0, 1
            )
            evidence = torch.stack([quality, prev, first, visible], -1)
            out, h = net(evidence[:, None], h)
            choice = out[:, 0].argmax(1)
            action = F.one_hot(choice, 5)[:, :4].bool() & active[:, None]
            if t == 0:
                correct_first = int((first.bool() == action).all(-1).sum())
            elapsed += active.long()
            invalid |= (action & ~present).any(1)
            active &= choice != 4
            counts += action.long()
            placed |= action & present & ~blocked & (counts > delay)
            if kind == "bumped" and t == 0:
                placed &= ~first.bool()
            prev = action.float()
            first.zero_()
        goals = (~present | placed | blocked).all(1)
        tried = ((counts >= 2) | ~blocked).all(1)
        report[kind] = [
            int((goals & tried & ~invalid & ~active).sum()),
            int(goals.sum()),
            int(active.sum()),
            int(invalid.sum()),
            correct_first,
            round(float(elapsed.float().mean()), 3),
        ]
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("n=2048 correct, possible, unfinished, invalid, first, mean decisions")
    for variant in (None, "u38"):
        result = measure(create(variant))
        print(variant or "u99", result, flush=True)
