"""Register physical print tables without changing any shared neural weights."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import checksum
from reference_policy import build
from sticker_registration import compile_layout
from training.kit_data import prepare
from unseen_catalogue import _fixed, extend


def attach_card(existing, added):
    if "binding" not in existing or "sticker_keys" in existing:
        raise ValueError("Use the multi-kit catalogue")
    template = added.copy()
    keys = template.pop("sticker_keys")
    artwork = template["sources"]
    refs = existing["sources"]
    if not isinstance(refs, list):
        raise TypeError("Missing catalogue sources")
    known = [s for s in refs if s["archive"] == artwork["archive"]]
    if known and known != [artwork]:
        raise ValueError("Registered artwork has different commands")
    if known:
        try:
            torch.testing.assert_close(
                _fixed(existing), _fixed(template), rtol=0, atol=0
            )
        except AssertionError as e:
            raise ValueError("Different source weights") from e
        state = existing.copy()
        index = refs.index(artwork) + 2
        if not torch.equal(
            existing["names"][index * 24 : (index + 1) * 24], template["names"][48:]
        ):
            raise ValueError("Changed command memory")
    else:
        state = extend(existing, template)
        index = len(refs) + 2
    banks = dict(existing.get("layout_banks", {}))
    banks[index] = keys
    state["layout_banks"] = dict(sorted(banks.items()))
    return state


@torch.inference_mode()
def compile_all(existing, package, assignments):
    for archive, card, layout in assignments:
        added = compile_layout(package, archive, card, json.loads(layout.read_text()))
        existing = attach_card(existing, added)
    build(existing)
    return existing


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--existing", type=Path, required=True)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument(
        "--kit",
        type=Path,
        nargs=3,
        metavar=("ZIP", "JSON", "LAYOUT"),
        action="append",
        required=True,
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    state = compile_all(
        torch.load(args.existing, mmap=True, weights_only=True),
        torch.load(args.package, mmap=True, weights_only=True),
        args.kit,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(state, args.output)
    print(
        "kits",
        len(state["grip"]),
        "changed",
        list(state["layout_banks"]),
        "sha",
        checksum(args.output),
    )
