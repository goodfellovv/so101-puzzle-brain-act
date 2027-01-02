"""U297. Check incremental registration against full registration with the originals."""

import torch

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_guard_package import same
from training.unseen_six import BASE, CARDS, DIGEST
from training.unseen_texture import read
from training.unseen_unknown_action import DIGEST as EXPECTED
from training.unseen_unknown_action import LAYER
from training.unseen_unknown_action import MODEL as INSTALLED
from training.unseen_widen import EXISTING, KIT, PACKAGE, SOURCE
from unseen_catalogue import compile_cards, extend


@torch.inference_mode()
def run():
    prepare()
    assert INSTALLED == EXISTING
    assert (
        checksum(BASE) == DIGEST
        and checksum(LAYER) == EXPECTED
        and checksum(EXISTING) == SOURCE
    )
    model = read(BASE)
    assert "alignment" not in model["core"]
    model["core"]["alignment"] = read(LAYER)
    if not PACKAGE.exists():
        torch.save(model, PACKAGE)
    print(
        "package",
        checksum(PACKAGE),
        "verified tensors",
        same(model, read(PACKAGE)),
        flush=True,
    )
    del model
    portable = read(PACKAGE)
    old = read(EXISTING)
    new = compile_cards(portable, [KIT])
    extended = extend(old, new)
    print("installed", len(extended["names"]) // 4, flush=True)
    fresh = compile_cards(portable, [*CARDS, KIT])
    count = same(extended, fresh)
    del fresh
    print("full registration identical tensors", count, flush=True)
    for base, difference, reason in (
        (extended, new, "Conflicting command names"),
        (old, compile_cards(read(BASE), [KIT]), "Different source weights"),
    ):
        try:
            extend(base, difference)
        except ValueError as e:
            assert reason == str(e)
            print("rejected", reason, flush=True)
        else:
            raise AssertionError(reason)
    print("passed", len(extended["names"]) == 42 * 4, flush=True)


if __name__ == "__main__":
    run()
