"""Re-integrate every issued joint target on the high-detail MuJoCo dynamics."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from library_scene import inventory
from library_series import (
    REFERENCE,
    REGISTERED,
    TRIO_DISTRIBUTIONS,
    WEIGHTS,
    cases,
    frozen,
    protocol,
)
from library_trial import KitTask
from pixel_layout import NAME, layout
from sim import Sim
from trio_scene import mix
from verify_neural import replay, require


def verify(folder, weights):
    plan = json.loads((folder / "plan.json").read_text())
    rows = json.loads((folder / "results.json").read_text())
    seed = int(plan["seed"])
    jobs = cases(seed, plan["distribution"])
    registered = plan["distribution"] in REGISTERED
    require(
        plan["factory"] == (REFERENCE if registered else WEIGHTS)
        and plan["frozen"] == frozen(weights, plan["distribution"], plan.get("kit")),
        "implementation or data changed",
    )
    require(
        plan["cases"] == jobs
        and plan["ticks"] == 5000
        and plan["settle"] == 30
        and plan["required"] == 8,
        "invalid protocol",
    )
    require(
        rows["complete"] and len(rows["trials"]) == len(jobs) == 10, "missing trials"
    )
    hits, number, full, corrected, total = 0, 0, 0, 0, 0
    delta = np.zeros(6)
    ref = protocol(plan, weights) if registered else None
    if registered:
        import torch

        from reference_protocol import bind_catalogue

        source = torch.load(weights, weights_only=True, mmap=True)
    env = Sim(render=False)
    try:
        for i, (row, (label, count)) in enumerate(
            zip(rows["trials"], jobs, strict=True)
        ):
            path = folder / f"{i:02}.npz"
            require(
                row == json.loads(path.with_suffix(".json").read_text()),
                "summary differs",
            )
            require(
                (row["seed"], row["index"], row["label"], row["count"])
                == (seed, i, label, count),
                "changed schedule",
            )
            require(row["trace_sha256"] == checksum(path), "trace hash")
            if plan["distribution"] == "library-open-v1":
                require(
                    row.get("foreign_art")
                    == {
                        "generator": ("patterns", "spots")[i % 2],
                        "texture_seed": str((seed << 8) | i),
                    },
                    "foreign texture assignment",
                )
            else:
                require("foreign_art" not in row, "unexpected alternate artwork")
            rng = np.random.default_rng([seed, i, 6513])
            trio = registered or plan["distribution"] in TRIO_DISTRIBUTIONS
            require(row.get("collections", 2) == (3 if trio else 2), "collection count")
            task = KitTask(label, (mix if trio else inventory)(rng, label // 6, count))
            if registered:
                task.command = ref.labels[label]
                if len(ref.kit) == 3:
                    from reference_scene import layout_of

                    task.stickers = layout_of(ref.kit[2])
                expected = bind_catalogue(
                    task, source, ref.metadata["sources"], ref.labels
                )
                require(
                    {
                        k: row[k]
                        for k in ("catalogue_index", "catalogue_size")
                        if k in row
                    }
                    == expected,
                    "catalogue metadata mismatch",
                )
                require(
                    row["weights"] == ref.digest
                    and row.get("public_scene")
                    and row["sources"] == ref.metadata["sources"],
                    "registered pictures mismatch",
                )
            with np.load(path) as log:
                hit = replay(
                    env, layout, seed, None, i, dict(row, key=NAME), log, kit_task=task
                )
                hits += hit
                full += hit * int(count == 4)
                number += int(
                    row["number"] == count and row["predicted"] == row["available"]
                )
                n = row["steps"]
                if n:
                    delta = np.maximum(
                        delta, np.abs(log["action"] - log["raw"][:n]).max(0)
                    )
                corrected += row["clipped_ticks"]
                total += n
    finally:
        env.close()
    require(
        (hits, full, number)
        == (rows["successes"], rows["full_assemblies"], rows["correct_inventory"]),
        "wrong totals",
    )
    require(rows["passed"] == (plan["acceptance"] and hits >= 8), "incorrect verdict")
    result = {
        "seed": str(seed),
        "distribution": plan["distribution"],
        "replayed": 10,
        "successes": hits,
        "full": full,
        "inventory": number,
        "commands": total,
        "clipped": corrected,
        "max_clip_rad": delta.tolist(),
        "stopped": sum(row["stopped"] for row in rows["trials"]),
        "network_pairs": sum(row["audit"]["brain"] for row in rows["trials"]),
    }
    print(result, flush=True)
    write(folder / "verified.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--weights", type=Path, default=Path("checkpoints/library/k10.pt"))
    args = p.parse_args()
    verify(args.folder, args.weights)
