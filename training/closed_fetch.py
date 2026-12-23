"""Fetch the immutable public controller and optional compact training set."""

import argparse
from pathlib import Path

from training.auto_fetch import BASE, NAME, TEACHER, get, unpack

MODEL = "8b91390be19010e11dd54e0408004a0c6f833208"
FEEDBACK = "254b19d8990203e14415c4d12377095697e16aa9"
RISK = "9de7f508323bda4984f24e07d94c0b08c5dab864"
RELIABLE = "6035870c8ae069f752f518fcae5cb6929f0c96394c8430dec727f280d4680b76"
FOCUS = "c1517e46b391aeec7f68a1bf3b0f57d143f7df91"
IDENTITY = "573861183046eabc4d9546cf693d563cfcd5412154858931849a8686bb30690f"
INTEGRATED = "225da32a29befbfc448f9bdfb539afb2e3411dd4"
COMBINED = "03d9cde9776f899fe9c4a171d6310e7d0263b9b908b89f686acc139875685590"
DATA = "b133fd5547a5e73d1f97b4f34163d851f8fa1eb1"
CHECKPOINT = "002d87591d20d8649ce4922f452ca9f03b4018e7a53297f95e3a4284e7dbfd92"
COMPARE = "996f88f2d25d396b7ba630a752a6665187277bace75713ea92954f3426d2f2a4"
ARCHIVE = "008b0654e196bb7427249228b5939f9154478f001131e0579d611a4cfe7dd5c9"


MODELS = {
    "focus": (FOCUS, IDENTITY),
    "combined": (INTEGRATED, COMBINED),
    "reliable": (RISK, RELIABLE),
    "compare": (FEEDBACK, COMPARE),
    "recurrent": (MODEL, CHECKPOINT),
}


def install(training=False, only=None):
    for name in [only] if only else MODELS:
        revision, digest = MODELS[name]
        get(
            f"{BASE}{NAME}/resolve/{revision}/closed/{name}.pt",
            f"checkpoints/closed/{name}.pt",
            digest,
        )
    if training:
        path = get(
            f"{BASE}datasets/{NAME}-data/resolve/{DATA}/closed/training-c37.zip",
            Path("downloads") / "closed-training-c37.zip",
            ARCHIVE,
        )
        unpack(
            path,
            [
                "data/closed/attention.npy",
                "data/closed/crops-0.pt",
                "data/closed/crops-1.pt",
                "data/closed/feedback.npy",
                "data/closed/mount.npz",
                *(
                    f"data/closed/landing-{name}-{index}.npy"
                    for name in ("learn-compare", "check-compare-calibrated")
                    for index in (0, 1)
                ),
                "data/closed/order.npy",
                "data/closed/pairs.npy",
                "data/closed/withdraw.npy",
                "data/float/chains.npy",
                "data/float/shrink_old.npy",
                "data/float/shrink_new.npy",
                "data/D040.npz",
                "data/D048.npz",
                *(f"data/autonomous/held{i}.npz" for i in range(8)),
            ],
        )
        get(
            TEACHER,
            "checkpoints/float/policy.pt",
            "ac39353cb7843c9ee803b2d95631bc2f0c68137472459541f348e7e0a2c02cf7",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--training", action="store_true")
    p.add_argument(
        "--only", choices=MODELS, help="Download one controller for inference"
    )
    install(**vars(p.parse_args()))
