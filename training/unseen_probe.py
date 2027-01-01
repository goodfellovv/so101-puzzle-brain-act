"""Score additional in-hand observations against saved, validated post-run logs."""

import json
from pathlib import Path

import torch

from brain_act.unseen import DepthEncoder
from evaluate import write
from library_scene import ROOT
from reference_policy import feature
from reference_setup import MANIFEST as DOGS
from reference_setup import card
from training.unseen_audit import inspect
from training.unseen_grip_data import MODELS
from training.unseen_grip_fit import quantiles
from training.unseen_side import bank, pixels
from training.vegetables import ARCHIVE, MANIFEST


def probe(mode):
    source, manifest = (ROOT / "dogs.zip", DOGS) if mode == 57 else (ARCHIVE, MANIFEST)
    art = card(source, json.loads(manifest.read_text()))[0]
    depth = DepthEncoder()
    depth.load_state_dict(torch.load(MODELS / "u03.pt", weights_only=True))
    model = torch.load(MODELS / "u05.pt", weights_only=True)
    ref = bank(model, art)

    def test(row, rgb, truth, act):
        v = rgb[:, :, :108, 32:144]
        query = feature(pixels(v), model["reliability"])
        k = ref[row["part"]]
        row.update(
            depth=truth,
            base=float(act.contact.vision(rgb)[1]),
            u03=float(depth(v)),
            u05=int((query @ k.T).argmax()),
        )

    return test


def stats(out):
    rows = [row for ep in out for row in ep["readings"] if row["valid"]]
    for group in (rows, [r for r in rows if r["mode"] >= 5]):
        for key in ("base", "u03"):
            d = torch.tensor([r[key] - r["depth"] for r in group])
            print("depth", key, len(group), quantiles(d))
        for key in ("read", "u05"):
            print(
                "orientation", key, len(group), sum(r[key] != r["pose"] for r in group)
            )
        print(
            "wrong poses",
            [(r["tick"], r["pose"], r["u05"]) for r in group if r["u05"] != r["pose"]],
        )


if __name__ == "__main__":
    result = inspect(probe)
    write(Path("experiments/unseen/results/u05.json"), result)
    stats(result)
