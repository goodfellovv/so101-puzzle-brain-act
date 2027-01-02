"""Re-integrate a registered series from its public traces without the source JPEGs.

For full camera replay (unrecorded frames) use training.unseen_check with the
original kit. Here the references for the command names are in Git and the
digest of the original artwork must match both Git and the model.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from evaluate import checksum
from library_scene import COMMANDS
from library_series import REGISTERED, VARIETY, cases, kit_at
from library_trial import KitTask
from pixel_layout import NAME, layout
from reference_protocol import bind_catalogue
from sim import Sim
from trio_scene import mix
from verify_neural import replay, require


def read(path):
    return json.loads(path.read_text())


def verify(archive, weights, series):
    if not series.startswith("u") or not series[1:].isdigit():
        raise ValueError("Expected series identifier such as u329")
    record = Path("experiments/unseen") / series
    plan = read(record / "plan.json")
    results = read(record / "results.json")
    verified = read(record / "verified.json")
    seed = int(plan["seed"])
    distribution = plan["distribution"]
    require(distribution in REGISTERED, "unknown series")
    require(plan["cases"] == cases(seed, distribution), "invalid schedule")
    require(len(results["trials"]) == 10 and results["complete"], "incomplete results")
    signature = checksum(weights)
    require(plan["frozen"][str(weights)] == signature, "unexpected model")
    state = torch.load(weights, mmap=True, weights_only=True)
    env = Sim(render=False)
    hits = sent = 0
    try:
        with ZipFile(archive) as z:
            require(len(z.namelist()) == len(set(z.namelist())), "duplicate paths")
            for name in ("plan", "results", "verified", "control"):
                path = record / (name + ".json")
                require(
                    z.read(f"{series}/{path.name}") == path.read_bytes(),
                    "different " + name,
                )
            for i, (row, (label, count)) in enumerate(
                zip(results["trials"], plan["cases"], strict=True)
            ):
                art, card, *stickers = map(str, kit_at(plan, i))
                require(checksum(Path(card)) == plan["frozen"][card], "command list")
                if distribution == VARIETY:
                    require(
                        checksum(Path(art)) == plan["frozen"][art],
                        "registered image archive",
                    )
                labels = COMMANDS + tuple(x[1] for x in read(Path(card)))
                refs = {"archive": plan["frozen"][art], "card": plan["frozen"][card]}
                path = f"{series}/{i:02}"
                require(json.loads(z.read(path + ".json")) == row, "changed trial")
                require(
                    (row["index"], row["seed"], row["label"], row["count"])
                    == (i, seed, label, count),
                    "changed schedule",
                )
                require(
                    row["weights"] == signature and row["sources"] == refs,
                    "wrong registration",
                )
                rng = np.random.default_rng([seed, i, 6513])
                task = KitTask(label, mix(rng, label // 6, count))
                task.command = labels[label]
                if stickers:
                    from reference_scene import layout_of

                    require(
                        checksum(Path(stickers[0])) == plan["frozen"][stickers[0]],
                        "sticker table",
                    )
                    task.stickers = layout_of(Path(stickers[0]))
                expected = bind_catalogue(task, state, refs, labels)
                require(
                    all(row[k] == v for k, v in expected.items()), "catalogue mismatch"
                )
                data = z.read(path + ".npz")
                require(
                    hashlib.sha256(data).hexdigest() == row["trace_sha256"],
                    "corrupt trace",
                )
                with np.load(io.BytesIO(data), allow_pickle=False) as log:
                    hits += replay(
                        env,
                        layout,
                        seed,
                        None,
                        i,
                        dict(row, key=NAME),
                        log,
                        kit_task=task,
                    )
                    sent += len(log["action"])
    finally:
        env.close()
    require(
        sent == verified["commands"]
        and hits == verified["successes"] == results["successes"],
        "totals",
    )
    print(
        series,
        "physics",
        len(results["trials"]),
        "commands",
        sent,
        "successes",
        hits,
        "seed",
        seed,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("series")
    args = p.parse_args()
    verify(args.archive, args.weights, args.series)
