"""Fetch the immutable public C14 checkpoint and optional compact training set."""

import argparse
from pathlib import Path

from training.auto_fetch import BASE, NAME, TEACHER, get, unpack

MODEL = "8b91390be19010e11dd54e0408004a0c6f833208"
DATA = "93d5e14e82b272601aea9baf71e646f8c6167ffc"
CHECKPOINT = "002d87591d20d8649ce4922f452ca9f03b4018e7a53297f95e3a4284e7dbfd92"
ARCHIVE = "b970e608f4d4af04c9608ccc067ede81f385cfbe6a985bfda7d28f8cca3aa39b"


def install(training=False):
    get(
        f"{BASE}{NAME}/resolve/{MODEL}/closed/recurrent.pt",
        "checkpoints/closed/recurrent.pt",
        CHECKPOINT,
    )
    if training:
        path = get(
            f"{BASE}datasets/{NAME}-data/resolve/{DATA}/closed/training.zip",
            Path("downloads") / "closed-training.zip",
            ARCHIVE,
        )
        unpack(
            path,
            [
                "data/closed/attention.npy",
                "data/closed/feedback.npy",
                "data/closed/mount.npz",
                "data/closed/order.npy",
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
