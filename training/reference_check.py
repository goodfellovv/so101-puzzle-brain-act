"""Re-integrate the K57 diagnostics using the full dynamics, including failures."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from library_trial import KitTask
from pixel_layout import NAME, layout
from reference_protocol import options, schedule
from sim import Sim
from trio_scene import mix
from verify_neural import replay, require


def verify(folder, protocol):
    require(
        checksum(protocol.weights) == protocol.digest, "different reference checkpoint"
    )
    env = Sim(render=False)
    results = []
    try:
        for index, (label, count) in enumerate(protocol.trials):
            path = folder / f"{index:02}.npz"
            row = json.loads(path.with_suffix(".json").read_text())
            require(
                (
                    row["seed"],
                    row["index"],
                    row["label"],
                    row["count"],
                    row["collections"],
                )
                == (protocol.seed, index, label, count, 3),
                "schedule mismatch",
            )
            require(
                row["weights"] == protocol.digest
                and row["trace_sha256"] == checksum(path),
                "checkpoint or recording mismatch",
            )
            rng = np.random.default_rng([protocol.seed, index, 6513])
            task = KitTask(label, mix(rng, label // 6, count))
            task.command = protocol.labels[label]
            require(
                row.get("sources") == protocol.metadata.get("sources"), "unexpected kit"
            )
            with np.load(path) as trace:
                hit = replay(
                    env,
                    layout,
                    protocol.seed,
                    None,
                    index,
                    dict(row, key=NAME),
                    trace,
                    kit_task=task,
                )
            results.append(
                {
                    "command": task.command,
                    "available": count,
                    "placed": len(row["placed"]),
                    "commands": row["steps"],
                    "hit": bool(hit),
                }
            )
    finally:
        env.close()
    report = {
        "seed": protocol.seed,
        "diagnostic": True,
        "weights": protocol.digest,
        "cases": results,
        "positive_hits": sum(r["hit"] for r in results if r["available"]),
        "empty_correct": all(r["hit"] for r in results if not r["available"]),
    }
    write(folder / "verified.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path, default=Path("outputs/library/k57"), nargs="?")
    options(p)
    args = p.parse_args()
    verify(args.folder, schedule(args.kit, args.benchmark))
