"""Offline registration for six pictures with independent sticker arrangements.

Each physical side records (picture, quadrant, CCW quarter turns as printed).
Only the visual keys leave this module. Nothing here operates on live frames.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def standard():
    return [[[i, j, 0] for i in range(6)] for j in range(4)]


def validate(layout):
    if (
        not isinstance(layout, list)
        or len(layout) != 4
        or any(not isinstance(row, list) or len(row) != 6 for row in layout)
    ):
        raise ValueError("Supply the six physical sides of each of four blocks")
    ids = set()
    for row in layout:
        for record in row:
            if (
                not isinstance(record, list)
                or len(record) != 3
                or any(
                    type(v) is not int or v not in range(n)
                    for v, n in zip(record, (6, 4, 4), strict=True)
                )
            ):
                raise ValueError(
                    "Each sticker needs [picture 0..5, quadrant 0..3, turn 0..3]"
                )
            picture, part, _ = record
            ids.add((picture, part))
        if len({r[0] for r in row}) != 6:
            raise ValueError("One sticker of each picture is required per block")
    if len(ids) != 24:
        raise ValueError("Duplicate or missing quadrant")


def frames():
    # Order and local right axes of the six physical plates, also used in scene.xml.
    normal = np.array(
        [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]
    )
    right = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0]]
    )
    base = np.stack([right, np.cross(normal, right), normal], axis=2)
    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    return base[:, None] @ np.stack(
        [np.linalg.matrix_power(quarter, i) for i in range(4)]
    )


def views(layout):
    """For each requested image, express all 24 prints in its own block frames."""
    validate(layout)
    axes = frames()
    keys = {
        tuple(m.flat): (i, j) for i, row in enumerate(axes) for j, m in enumerate(row)
    }
    slots = np.full((6, 4, 6, 2), -1, dtype=int)
    for block in layout:
        for face, (picture, part, turn) in enumerate(block):
            # A change of basis for the reference artwork only. It fixes the
            # requested sticker upright on the canonical side for this image.
            transform = axes[picture, 0] @ axes[face, turn].T
            for other, (label, subpart, k) in enumerate(block):
                slot, angle = keys[tuple((transform @ axes[other, k]).flat)]
                slots[picture, part, slot] = [6 * subpart + label, angle]
    assert (slots >= 0).all()
    return slots


def compile_layout(package, archive, manifest, layout):
    import torch
    from torch.nn import functional as F

    from reference_setup import card
    from training.trio_projection import encode, rows
    from training.unseen_side import bank
    from unseen_setup import install

    addresses = views(layout)
    images, _ = card(archive, json.loads(manifest.read_text()))
    state = install(package, archive, manifest)
    a, b, _ = package["projections"]
    records = []
    for group in addresses:
        refs = torch.stack(
            [images[j].rot90(int(k), (-2, -1)) for j, k in group.reshape(24, 2)]
        )
        # Keep the interleaved channel storage of reference_setup.card.
        # Its layout affects reductions over the pixels on CPU.
        refs = refs.contiguous(memory_format=torch.channels_last)
        x = rows(refs)
        records.append(
            (
                encode(F.linear(x, a)),
                encode(F.linear(x, b)),
                bank(package["side"], refs),
            )
        )
    # Cell verification always compares with the upright requested picture.
    state["sticker_keys"] = dict(
        zip(
            ("top", "hand", "grip"),
            (torch.stack(seq) for seq in zip(*records, strict=True)),
            strict=True,
        )
    )
    return state


if __name__ == "__main__":
    import torch

    from evaluate import checksum
    from reference_policy import build
    from training.kit_data import prepare

    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--kit", required=True, nargs=2, type=Path, metavar=("ZIP", "JSON"))
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--layout", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    weights = torch.load(args.package, weights_only=True, mmap=True)
    layout = json.loads(args.layout.read_text())
    with torch.inference_mode():
        state = compile_layout(weights, *args.kit, layout)
        # Match the validated experimental checkpoint. PyTorch sets module
        # assignment metadata when loading its state dictionaries.
        build(state)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(state, args.output)
    print("layout", checksum(args.layout), "model", checksum(args.output))
