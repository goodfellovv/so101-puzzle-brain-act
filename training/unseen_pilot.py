"""Reuse locked diagnostic layouts, with no training or selection on acceptance."""

import argparse
from dataclasses import replace
from pathlib import Path

from evaluate import checksum
from reference_protocol import schedule
from reference_rollout import episode
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("version")
    p.add_argument("indices", nargs="+", type=int)
    args = p.parse_args()
    path = MODELS / (args.version + ".pt")
    protocol = schedule((ARCHIVE, MANIFEST), Path("outputs/library/k58"))
    for index in args.indices:
        episode(
            index,
            Path("outputs/unseen") / args.version,
            replace(protocol, weights=path, digest=checksum(path)),
        )
