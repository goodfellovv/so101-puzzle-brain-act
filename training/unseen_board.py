"""Measure reference-based placement judgement, including actual decisions at rest."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from brain_act import placement
from brain_act.neural import text_input
from library_scene import ROOT
from reference_policy import load
from training.kit_data import OUT, prepare
from training.trio_cells import references
from training.trio_reference import prints


def rates(board, data):
    x, y = data
    hit = torch.cat([board.compare(chunk) for chunk in x.split(48)]) > 0
    return [
        round(float(hit[y == i].float().mean()), 4) for i in range(int(y.max()) + 1)
    ]


def dev():
    synthetic = torch.load(ROOT / "k47-1.pt", weights_only=True, mmap=True)
    ref = references(torch.cat([prints(i) for i in range(3)]))
    x, y = torch.load(ROOT / "k66-dev.pt", weights_only=True, mmap=True)
    edges = (
        torch.stack([x, ref[torch.arange(len(x)) % 18]], 2).flatten(0, 1),
        y.flatten(),
    )
    return synthetic, edges


def pilots(board, path):
    b = load(path).brain
    b.board.verify = board.verify
    folder = Path("outputs/library") / ("k57" if path.name == "k56.pt" else "k59")
    for i in range(3):
        data = folder / f"{i:02}.npz"
        row = json.loads(data.with_suffix(".json").read_text())
        cmd = text_input(row["command"])
        context = b.initial()
        with np.load(data) as log:
            hashes = log["sha256"]
            for t, decision, _ in row["decisions"]:
                top = torch.from_numpy(log[f"top{t}"])
                assert hashlib.sha256(top.numpy()).hexdigest() == hashes[t, 0]
                _, _, context, _ = b(
                    cmd, top.permute(2, 0, 1)[None].float() / 255, context
                )
                print(
                    row["command"],
                    t,
                    decision,
                    context[3][0].numpy().round(3),
                    flush=True,
                )


@torch.inference_mode()
def check():
    prepare()
    syn, edges = dev()
    for name in ("k50", "k67"):
        if name == "k50":
            board = load(OUT / "k56.pt").brain.board
        else:
            board = placement.build(
                torch.load(OUT / "k67.pt", weights_only=True, mmap=True)
            ).brain.board
        print(name, "K47", rates(board, syn), "K66", rates(board, edges), flush=True)
        for path in [OUT / "k56.pt", Path("outputs/library/k58/model.pt")]:
            pilots(board, path)


if __name__ == "__main__":
    check()
