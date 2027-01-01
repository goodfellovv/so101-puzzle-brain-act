"""Offline compilation of multiple six-picture cards into a single neural controller."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import checksum
from library_scene import COMMANDS
from reference_setup import names
from training.kit_data import prepare
from unseen_setup import install


@torch.inference_mode()
def compile_cards(package, cards):
    if not cards:
        raise ValueError("Provide at least one pair of ZIP and JSON files")
    items = [install(package, archive, manifest) for archive, manifest in cards]
    if len(items) == 1:
        return items[0]
    state = items[0].copy()
    instructions = COMMANDS + tuple(
        prompt
        for _, manifest in cards
        for _, prompt in json.loads(manifest.read_text())
    )
    state["names"] = names(instructions)
    for k, n in (("top", 24), ("hand", 24), ("grip", 1)):
        state[k] = torch.cat([items[0][k], *(v[k][-n:] for v in items[1:])])
    state["prototypes"] = torch.cat(
        [items[0]["prototypes"], *(v["prototypes"][:, -6:] for v in items[1:])], 1
    )
    # Every collection uses the same six face embeddings and four piece embeddings.
    goal = state["goal"].copy()
    w = goal["weight"]
    goal["weight"] = torch.cat(
        [w[:, :12], w[:, 12:18].repeat(1, len(items)), w[:, -4:]], 1
    )
    state["goal"] = goal
    state["sources"] = [s["sources"] for s in items]
    return state


if __name__ == "__main__":
    prepare()
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", required=True, action="append", nargs=2, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package = torch.load(args.package, weights_only=True, mmap=True)
    state = compile_cards(package, args.kit)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(state, args.output)
    print("commands", len(state["names"]) // 4, "model", checksum(args.output))
