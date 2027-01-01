"""Install six new targets from their artwork without updating model parameters."""

import argparse
import json
from pathlib import Path

import torch

from evaluate import checksum
from library_scene import COMMANDS, NAMES, ROOT
from reference_setup import card, names, register
from training.kit_data import OUT, prepare
from training.trio_projection import by_command, encode, rows
from training.trio_reference import prints
from training.unseen_grip_data import MODELS
from training.unseen_side import bank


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


def portable(state):
    """Remove all supplemental reference features. Keep shared projection weights."""
    core = {
        k: v
        for k, v in state.items()
        if k not in ("names", "top", "hand", "prototypes", "grip", "sources")
    }
    for k, n in (("top", 48), ("hand", 48), ("grip", 2)):
        core[k] = state[k][:n].clone()
    core["prototypes"] = state["prototypes"][:, :12].clone()
    return {
        "core": core,
        "side": torch.load(MODELS / "u05.pt", weights_only=True),
        "projections": torch.load(OUT / "k45.pt", weights_only=True),
    }


@torch.no_grad()
def install(package, archive, manifest):
    """Add six targets by frozen linear projections, without simulator or optimizer."""
    from torch.nn import functional as F

    images, labels = card(archive, json.loads(manifest.read_text()))
    a, b, p = package["projections"]
    core = package["core"]
    x = rows(images)
    return dict(
        core,
        names=names(COMMANDS + labels),
        top=torch.cat([core["top"], encode(F.linear(x, a))]),
        hand=torch.cat([core["hand"], encode(F.linear(x, b))]),
        prototypes=torch.cat(
            [core["prototypes"], by_command(F.linear(x, p)).transpose(0, 1)], 1
        ),
        grip=torch.cat([core["grip"], bank(package["side"], images)[None]]),
        sources={"archive": checksum(archive), "card": checksum(manifest)},
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--kit", type=Path, nargs=2, required=True, metavar=("ZIP", "JSON"))
    p.add_argument("--package", type=Path, help="Frozen weights for arbitrary cards")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    state = (
        install(torch.load(args.package, weights_only=True, mmap=True), *args.kit)
        if args.package
        else enroll(*args.kit)
    )
    torch.save(state, args.output)
    print("model", args.output, checksum(args.output))
