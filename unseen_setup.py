"""Install six new targets from their artwork without updating model parameters."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import checksum
from library_scene import COMMANDS, NAMES, ROOT
from reference_setup import register, card
from training.kit_data import prepare, OUT
from training.trio_reference import prints
from training.unseen_side import bank
from training.unseen_grip_data import MODELS


@torch.no_grad()
def enroll(archive, manifest):
    state = register([(archive, manifest)])
    side = torch.load(MODELS / "u05.pt", weights_only=True)
    old, _ = card(
        ROOT / "tales.zip",
        [[label, cmd] for label, cmd in zip(NAMES[1], COMMANDS[6:], strict=True)],
    )
    new, _ = card(archive, json.loads(manifest.read_text()))
    grip = torch.stack([bank(side, x) for x in (prints(0), old, new)])
    check = torch.load(OUT / "k67.pt", weights_only=True, mmap=True)
    prefix = "brain.board.verify."
    verify = {
        "encoder." + k.removeprefix(prefix): v
        for k, v in check["model"]["base"].items()
        if k.startswith(prefix)
    }
    verify.update({"judge." + k: v for k, v in check["judge"].items()})
    return dict(
        state, multi=True, grip=grip, reliability=side["reliability"], verifier=verify
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--kit", type=Path, nargs=2, required=True, metavar=("ZIP", "JSON"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(enroll(*args.kit), args.output)
    print("model", args.output, checksum(args.output))
