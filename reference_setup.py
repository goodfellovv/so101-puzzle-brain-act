"""Install new sets of reference images in a frozen policy, with no simulator rollout."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from brain_act.neural import text_input
from evaluate import checksum
from library_scene import COMMANDS, NAMES, ROOT
from training.kit_data import OUT, prepare
from training.trio_projection import by_command, encode, rows
from training.trio_reference import PrintReader, prints, rotate
from training.trio_transfer import read

BASES = ("k34", "k44", "k45", "k46", "k48", "k50", "k53")
MANIFEST = Path("experiments/library/cards/dogs.json")


def card(archive, manifest):
    if len(manifest) != 6 or any(
        not isinstance(row, list)
        or len(row) != 2
        or not all(isinstance(s, str) and s.strip() for s in row)
        for row in manifest
    ):
        raise ValueError("Provide six pairs of file prefix and exact command")
    labels, commands = zip(*manifest, strict=True)
    if len(set(labels)) != 6 or any("/" in s or chr(92) in s for s in labels):
        raise ValueError("Use six unique bare file prefixes")
    names = [f"{label}{part}.jpg" for part in range(1, 5) for label in labels]
    images = []
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(names):
            raise ValueError("Expected exactly 24 named JPEG tiles numbered 1 to 4")
        for key in names:
            if z.getinfo(key).file_size > 8_000_000:
                raise ValueError(key)
            with Image.open(io.BytesIO(z.read(key))) as source:
                if (
                    source.format != "JPEG"
                    or source.width != source.height
                    or not 64 <= source.width <= 2048
                ):
                    raise ValueError(key)
                images.append(np.array(source.convert("RGB").resize((16, 16))))
    return torch.tensor(np.stack(images)).permute(
        0, 3, 1, 2
    ).float() / 127.5 - 1, commands


def names(commands):
    forms = [
        s
        for cmd in commands
        for s in (
            cmd,
            cmd.removesuffix("."),
            cmd.lower(),
            cmd.lower().removesuffix("."),
        )
    ]
    if any(len(s.encode("utf8")) > 96 for s in forms):
        raise ValueError("Prompt exceeds 96 UTF-8 bytes")
    owners = {}
    for i, form in enumerate(forms):
        if owners.setdefault(form, i // 4) != i // 4:
            raise ValueError("Conflicting command names")
    return torch.cat([text_input(s) for s in forms]) / 128


@torch.no_grad()
def register(cards):
    if not cards:
        raise ValueError("Expected at least one supplementary kit")
    commands = COMMANDS
    pictures = []
    for archive, manifest in cards:
        images, labels = card(archive, json.loads(manifest.read_text()))
        pictures.append(images)
        commands += labels
    # The source policy has a four-piece goal and six faces per kit.
    base = read("k34")
    weights = base["brain.goal.0.weight"]
    goal = {
        "weight": torch.cat(
            [weights[:, :12], weights[:, :6].repeat(1, len(cards)), weights[:, -4:]], 1
        ),
        "bias": base["brain.goal.0.bias"],
    }
    a, b, p = read("k45")
    data = rows(torch.cat(pictures))
    old, _ = card(
        ROOT / "tales.zip",
        [[label, cmd] for label, cmd in zip(NAMES[1], COMMANDS[6:], strict=True)],
    )
    printed = torch.cat([prints(0), old, *pictures])
    m = PrintReader()
    m.load_state_dict(read("k44"))
    grip = m.prototypes(rotate(printed, int(m.direction))).reshape(-1, 4, 24, 1176)
    axis = torch.arange(32) - 15.5
    return {
        "base": base,
        "names": names(commands),
        "goal": goal,
        "top": torch.cat(
            [base["brain.view.appearance.keys"], encode(F.linear(data, a))]
        ),
        "hand": torch.cat(
            [base["act.attention.appearance.keys"], encode(F.linear(data, b))]
        ),
        "prototypes": torch.cat(
            [
                base["brain.board.prototype"],
                by_command(F.linear(data, p)).transpose(0, 1),
            ],
            1,
        ),
        "inventory": read("k48"),
        "verifier": read("k50"),
        "proposal": read("k46"),
        "focus": read("k53"),
        "grip": grip,
        "reliability": m.reliability.sigmoid(),
        "window": torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1),
    }


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--kit", nargs=2, type=Path, metavar=("ZIP", "JSON"), action="append"
    )
    p.add_argument("--output", type=Path, default=OUT / "k56.pt")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(
            "Choose a new --output file to preserve the installed policy"
        )
    src = args.kit or [(ROOT / "dogs.zip", MANIFEST)]
    state = register(src)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(state, args.output)
    print(
        "commands",
        state["names"].shape[0] // 4,
        "model",
        checksum(args.output),
        flush=True,
    )
    print("sources", {key: checksum(OUT / (key + ".pt")) for key in BASES})
