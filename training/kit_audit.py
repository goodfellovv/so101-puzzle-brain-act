"""Reproduce the exact RGB control calls including a wrist-only counterfactual."""

import argparse
import json
from pathlib import Path

from evaluate import write
from verify_neural import repredict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    row = json.loads((args.folder / f"{args.index:02}.json").read_text())
    plan = {
        "distribution": "library-dogs-v1"
        if row.get("collections") == 3
        else "library-open-v1"
        if "foreign_art" in row
        else "library-audit",
        "seed": row["seed"],
        "cases": {args.index: [row["label"], row["count"]]},
    }
    report = repredict(args.folder, plan, args.weights, 85, args.index)
    write(args.output, report)
    for sample in report["examples"]:
        print(
            sample["tick"],
            sample["goal"],
            sample["network"],
            sample["max_difference_rad"],
        )
    print(
        "peak wrist effect through 84",
        max(report["wrist_54_follow_up"], key=lambda x: x[1]),
    )


if __name__ == "__main__":
    main()
