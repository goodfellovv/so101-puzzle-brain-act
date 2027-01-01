"""U205. Validate neural scale fusion and an optional independent wrist module."""

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import build
from training.kit_data import prepare
from training.trio_projection import encode, rows
from training.unseen_coherence import reference
from training.unseen_disengagement import PRINT, net_state
from training.unseen_extension import passed, verify_motion
from training.unseen_grip_data import DATA, MODELS
from training.unseen_modulation_check import FROZEN, U191
from training.unseen_pool import FRESH, MODEL, count
from training.unseen_span import wider_field
from training.unseen_texture import read

BASE = MODELS / "u191-package.pt"
OUT = MODELS / "u205-package.pt"
GOAL = DATA / "u205.json"
POOL = "4e053f2d15617b6c013be96efd85451e22bf5aa0a58bbe8a9980e3adcd6a3efc"


def extra(state, wrist):
    assert checksum(BASE) == U191 and checksum(MODEL) == POOL
    layers = {"pool": read(MODEL), "second_field": wider_field(state["field"])}
    if wrist:
        path = MODELS / "u193.pt"
        assert checksum(path) == FROZEN
        layers["modulation"] = read(path)
    return layers


def save(wrist):
    assert not OUT.exists()
    package = read(BASE)
    core = package["core"]
    core.update(extra(core, wrist))
    torch.save(package, OUT)
    print("package", checksum(OUT), "wrist", wrist, flush=True)


def same(base, model, wrist):
    before, after = base.state_dict(), model.state_dict()
    assert before.keys() <= after.keys()
    for k, v in before.items():
        assert torch.equal(v, after[k]), k
    changed = after.keys() - before.keys()
    allowed = ["brain.inventory.pool.", "brain.view.second_field"]
    if wrist:
        allowed.append("act.focus.experts.")
    assert all(k.startswith(tuple(allowed)) for k in changed)
    assert all(any(k.startswith(prefix) for k in changed) for prefix in allowed)
    print("same tensors", len(before), "additional", len(changed), flush=True)


def verify_images(brain):
    project = read(BASE)["projections"][0]
    x, truth = read(DATA / "u201.pt")
    rows_seen = 0
    for g in range(FRESH["groups"]):
        images = reference(FRESH["first"] + g, FRESH["painter"])
        brain.view.appearance.keys[48:].copy_(encode(F.linear(rows(images), project)))
        start = g * 100
        batch = torch.from_numpy(
            np.load(FRESH["dest"] / f"views-{start:04d}.npy", mmap_mode="c")
        )
        for k, frame in enumerate(batch.split(2)):
            top = frame.permute(0, 3, 1, 2).float() / 255
            grid, white, _ = brain.adapt.grid(
                top, brain.adapt.initial().expand(len(frame), -1)
            )
            rgb = brain.adapt.sample(top, grid, white)
            actual = brain.scan(rgb, torch.eye(3)[2:].expand(len(frame), -1))
            idx = start + k * 2
            # Reproduce the training-time head with the same independent raw logits.
            goal = brain.inventory.pool(x[idx : idx + 2])
            pred = count(brain.inventory, goal)
            torch.testing.assert_close(
                actual[:, 6:10], goal.sigmoid(), atol=2e-6, rtol=1e-5
            )
            torch.testing.assert_close(actual[:, 10:], pred, atol=2e-5, rtol=1e-5)
            assert torch.equal(actual[:, 6:10] > 0.5, goal > 0)
            assert torch.equal(actual[:, 10:].argmax(1), pred.argmax(1))
            rows_seen += len(frame)
        print("matched inventory", rows_seen, flush=True)
    assert rows_seen == 120 and len(truth) == 600


@torch.inference_mode()
def run():
    assert all(passed(k) for k in ("u200", "u201", "u202", "u199"))
    assert not GOAL.exists() and not OUT.exists()
    wrist = passed("u203")
    shared = net_state(PRINT, "u191-package")
    addition = extra(shared, wrist)
    model = build(dict(shared, **addition))
    same(build(shared), model, wrist)
    check = build(dict(shared, modulation=addition["modulation"]) if wrist else shared)
    verify_motion(model, check)
    verify_images(model.brain)
    del model, shared, check
    save(wrist)
    same(
        build(net_state(PRINT, "u191-package")),
        build(net_state(PRINT, "u205-package")),
        wrist,
    )
    GOAL.write_text(json.dumps({"wrist": wrist}, indent=2) + "\n")
    print("passed True")


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    if p.parse_args().rebuild:
        save(**json.loads(GOAL.read_text()))
    else:
        run()
