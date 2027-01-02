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


def _sources(state):
    refs = state["sources"]
    return refs if isinstance(refs, list) else [refs]


def _fixed(state):
    """Reduce any registered catalogue to the common two-kit source weights."""
    n = 2 + len(_sources(state))
    result = state.copy()
    result.pop("sources")
    result.pop("binding", None)
    result.pop("layout_banks", None)
    keys = result.pop("names")
    if keys.shape != (24 * n, 96) or not torch.equal(keys[:48], names(COMMANDS)):
        raise ValueError("Invalid text memory")
    for key, width, dim in (
        ("top", 24, 0),
        ("hand", 24, 0),
        ("grip", 1, 0),
        ("prototypes", 6, 1),
    ):
        x = result[key]
        if x.size(dim) != width * n:
            raise ValueError(f"Incorrect number of entries for {key}")
        result[key] = x.narrow(dim, 0, width * 2)
    w = result["goal"]["weight"]
    if w.size(1) != n * 6 + 4 or not torch.equal(
        w[:, 12:-4], w[:, 12:18].repeat(1, n - 2)
    ):
        raise ValueError("Invalid shared goal embeddings")
    result["goal"] = dict(result["goal"], weight=torch.cat([w[:, :18], w[:, -4:]], 1))
    return result


@torch.inference_mode()
def extend(existing, additions, *, binding=None):
    """Append registered cards without needing the original artwork or mutating inputs."""
    try:
        torch.testing.assert_close(_fixed(existing), _fixed(additions), rtol=0, atol=0)
    except AssertionError as e:
        raise ValueError("Different source weights") from e
    names_a, names_b = existing["names"], additions["names"][48:]
    if "binding" in existing:
        if binding is not None:
            torch.testing.assert_close(existing["binding"], binding, rtol=0, atol=0)
        binding = existing["binding"]
    if "binding" in additions:
        raise ValueError("Provide the original registration as the addition")
    state = existing.copy()
    if binding is None:
        occupied = {row.numpy().tobytes() for row in names_a}
        if any(row.numpy().tobytes() in occupied for row in names_b):
            raise ValueError("Conflicting command names")
    else:
        from brain_act.name_evidence import NameEvidence

        NameEvidence().load_state_dict(binding)
        state["binding"] = binding
        enrolled = _sources(existing) + _sources(additions)
        if len({s["archive"] for s in enrolled}) != len(enrolled):
            raise ValueError("The same artwork cannot be enrolled twice")
        # Only exactly identical groups can share an alias in this version.
        owners = {}
        for group in torch.cat([names_a, names_b]).unflatten(0, (-1, 4)):
            key = group.numpy().tobytes()
            for item in group:
                if owners.setdefault(item.numpy().tobytes(), key) != key:
                    raise ValueError("Partially overlapping command variants")
    state["names"] = torch.cat([names_a, names_b])
    state["sources"] = [*_sources(existing), *_sources(additions)]
    for key, offset in (("top", 48), ("hand", 48), ("grip", 2)):
        state[key] = torch.cat([existing[key], additions[key][offset:]])
    state["prototypes"] = torch.cat(
        [existing["prototypes"], additions["prototypes"][:, 12:]], 1
    )
    a, b = existing["goal"]["weight"], additions["goal"]["weight"]
    state["goal"] = dict(existing["goal"], weight=torch.cat([a[:, :-4], b[:, 12:]], 1))
    return state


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
    parser.add_argument(
        "--existing",
        type=Path,
        help="Extend previously registered weights from the same package",
    )
    parser.add_argument(
        "--binding",
        type=Path,
        help="Trained shared-name layer for extending an existing catalogue",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    package = torch.load(args.package, weights_only=True, mmap=True)
    if args.existing is not None:
        state = torch.load(args.existing, weights_only=True, mmap=True)
        binding = torch.load(args.binding, weights_only=True) if args.binding else None
        for kit in args.kit:
            state = extend(state, compile_cards(package, [kit]), binding=binding)
    elif args.binding:
        parser.error("--binding requires --existing")
    else:
        state = compile_cards(package, args.kit)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(state, args.output)
    print("commands", len(state["names"]) // 4, "model", checksum(args.output))
