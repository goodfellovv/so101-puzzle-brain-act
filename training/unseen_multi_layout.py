"""U343. Combine the two visual reference tables with the U318 controller."""

import argparse
import json
import secrets
from pathlib import Path

from evaluate import checksum, write
from training.unseen_stickers import SOURCE, generated

BASE = Path("outputs/unseen/u343")
OUT = Path("checkpoints/unseen/u343.pt")
INITIAL = Path("checkpoints/unseen/u318.pt")
TABLE = Path("experiments/unseen/u343/islands.json")
KITCHEN = Path("experiments/unseen/u334/layout.json")
SOURCE_HASH = "1b5a8271dd8854d06c58a317dc4cdb82c5bc89f36cfa42392a763553874d5a8e"
ROOT = Path("experiments/unseen")


def seal():
    plan = TABLE.with_name("plan.json")
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    if not plan.exists():
        write(
            plan,
            {
                "seed": secrets.randbits(128),
                "source": SOURCE_HASH,
                "kitchen": checksum(KITCHEN),
            },
        )
    p = json.loads(plan.read_text())
    assert p["source"] == checksum(INITIAL) and p["kitchen"] == checksum(KITCHEN)
    values = generated(p["seed"])["layout"]
    if not TABLE.exists():
        write(TABLE, values)
    assert values == json.loads(TABLE.read_text())
    print("seed", p["seed"], "table", checksum(TABLE), flush=True)


def validate():
    import torch

    from layout_catalogue import attach_card, compile_all
    from reference_policy import build
    from sticker_registration import compile_layout
    from training.kit_data import prepare
    from training.unseen_guard_package import same
    from training.unseen_linked_catalogue import check, kit
    from training.unseen_stickers import DIGEST
    from training.unseen_widen import read

    prepare()
    assert checksum(INITIAL) == SOURCE_HASH and checksum(SOURCE) == DIGEST
    jobs = [(*kit("kitchen"), KITCHEN), (*kit("islands"), TABLE)]
    with torch.inference_mode():
        original, package = read(INITIAL), read(SOURCE)
        state = compile_all(original, package, jobs)
        assert sorted(state["layout_banks"]) == [7, 13]
        plain = state.copy()
        del plain["layout_banks"]
        print("unchanged", same(original, plain), flush=True)
        for i, (archive, card, layout) in zip((7, 13), jobs, strict=True):
            solo = compile_layout(
                package, archive, card, json.loads(layout.read_text())
            )
            assert same(solo["sticker_keys"], state["layout_banks"][i]) == 3
        reversed_state = compile_all(original, package, reversed(jobs))
        print("same reversed", same(state, reversed_state), flush=True)
        del reversed_state
        for bad in (
            dict(solo, sources={**solo["sources"], "card": "wrong"}),
            dict(solo, top=solo["top"][:-1]),
            dict(solo, language={}),
        ):
            try:
                attach_card(original, bad)
            except ValueError:
                continue
            raise AssertionError("Invalid source accepted")
        # A newly registered card is also allowed on an earlier catalogue.
        prefix = read(Path("checkpoints/unseen/u298.pt"))
        prefix["binding"] = original["binding"]
        expanded = attach_card(prefix, solo)
        assert list(expanded["layout_banks"]) == [7] and expanded["grip"].size(0) == 8
        del prefix, expanded, bad, solo
        net = build(state)
        keys = net.brain.view.appearance.keys
        labels = net.brain.binding.aliases
        for n in range(84):
            address = labels[n : n + 1]
            current = net.brain.prints(keys, address)
            for slot in (7, 13):
                face = address[0, 6 * slot : 6 * slot + 6].argmax().item()
                expected = state["layout_banks"][slot]["top"][face]
                assert torch.equal(expected, current[slot * 24 : slot * 24 + 24])
        # Include the 16 spelling variants of the two ambiguous names.
        del net
        check(state)
        if not OUT.exists():
            torch.save(state, OUT)
        print(
            "stored", same(read(OUT), state), checksum(OUT), "passed True", flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("seal", "validate"))
    {"seal": seal, "validate": validate}[p.parse_args().job]()
