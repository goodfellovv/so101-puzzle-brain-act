"""Fetch the immutable public controller and optional compact training set."""

import argparse
from pathlib import Path

from training.auto_fetch import BASE, NAME, TEACHER, get, unpack

MODEL = "8b91390be19010e11dd54e0408004a0c6f833208"
FEEDBACK = "254b19d8990203e14415c4d12377095697e16aa9"
RISK = "9de7f508323bda4984f24e07d94c0b08c5dab864"
RELIABLE = "6035870c8ae069f752f518fcae5cb6929f0c96394c8430dec727f280d4680b76"
DATA = "fd0170a4dffbd46a9bdc5c6f73c25b510ae06832"
CHECKPOINT = "002d87591d20d8649ce4922f452ca9f03b4018e7a53297f95e3a4284e7dbfd92"
COMPARE = "996f88f2d25d396b7ba630a752a6665187277bace75713ea92954f3426d2f2a4"
ARCHIVE = "85ffc824b2d6920c50d442da697b32da078404c6a4c9a90163cfb5bcd5f31e5c"


def install(training=False):
    get(
        f"{BASE}{NAME}/resolve/{RISK}/closed/reliable.pt",
        "checkpoints/closed/reliable.pt",
        RELIABLE,
    )
    get(
        f"{BASE}{NAME}/resolve/{FEEDBACK}/closed/compare.pt",
        "checkpoints/closed/compare.pt",
        COMPARE,
    )
    get(
        f"{BASE}{NAME}/resolve/{MODEL}/closed/recurrent.pt",
        "checkpoints/closed/recurrent.pt",
        CHECKPOINT,
    )
    if training:
        path = get(
            f"{BASE}datasets/{NAME}-data/resolve/{DATA}/closed/training-c31.zip",
            Path("downloads") / "closed-training-c31.zip",
            ARCHIVE,
        )
        unpack(
            path,
            [
                "data/closed/attention.npy",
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
    install(**vars(p.parse_args()))
