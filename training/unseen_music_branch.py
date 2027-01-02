"""U284. Rerun a previously failed scene with a new policy. Never an acceptance score."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from library_trial import KitTask
from pixel_layout import NAME, layout
from reference_protocol import Protocol
from reference_rollout import episode
from reference_scene import commands
from sim import Sim
from training.kit_data import prepare
from training.unseen_six import BASE, DIGEST
from training.unseen_texture import read
from trio_scene import mix
from unseen_setup import install
from verify_neural import replay

CASE = 6
PROJECT = Path("experiments/unseen/u223")
ROOT = Path("outputs/unseen/u284")
MODEL = Path("checkpoints/unseen/u284.pt")


def setup():
    import torch

    plan = json.loads((PROJECT / "plan.json").read_text())
    kit = tuple(map(Path, plan["kit"]))
    assert all(checksum(f) == plan["frozen"][str(f)] for f in kit)
    assert checksum(BASE) == DIGEST
    fresh = install(read(BASE), *kit)
    if not MODEL.exists():
        torch.save(fresh, MODEL)
    from training.unseen_guard_package import same

    same(fresh, read(MODEL))
    print("model", checksum(MODEL), flush=True)
    return Protocol(
        int(plan["seed"]),
        MODEL,
        checksum(MODEL),
        commands(*kit),
        tuple(tuple(r) for r in plan["cases"]),
        kit,
        public=True,
    )


def compare(source):
    protocol = setup()
    before = json.loads((PROJECT / "results.json").read_text())["trials"][CASE]
    assert not before["success"]
    assert checksum(source) == before["trace_sha256"]
    path = ROOT / f"{CASE:02}.npz"
    row = json.loads(path.with_suffix(".json").read_text())
    assert checksum(path) == row["trace_sha256"]
    assert row["weights"] == protocol.digest
    for name in (
        "seed",
        "index",
        "command",
        "conditions",
        "displacement",
        "sources",
        "site",
    ):
        assert row[name] == before[name]
    label, n = protocol.trials[CASE]
    rng = np.random.default_rng([protocol.seed, CASE, 6513])
    task = KitTask(label, mix(rng, label // 6, n))
    task.command = protocol.labels[label]
    with np.load(path) as log, np.load(source) as old:
        env = Sim(render=False)
        try:
            ok = replay(
                env,
                layout,
                protocol.seed,
                None,
                CASE,
                dict(row, key=NAME),
                log,
                kit_task=task,
            )
        finally:
            env.close()
        assert bool(ok) == row["success"]
        width = min(len(log["action"]), len(old["action"]))
        different = np.flatnonzero((log["raw"][:width] != old["raw"][:width]).any(1))
        first = int(different[0]) if len(different) else None
        limit = width if first is None else first
        for key in ("qpos", "sha256", "goal", "event", "site"):
            np.testing.assert_array_equal(log[key][: limit + 1], old[key][: limit + 1])
        for key in ("action", "raw"):
            np.testing.assert_array_equal(log[key][:limit], old[key][:limit])
        delta = (
            float(np.abs(log["raw"][limit] - old["raw"][limit]).max())
            if first is not None
            else 0
        )
    passed = first == 4112 and row["success"] and row["stopped"]
    write(
        ROOT / "comparison.json",
        {
            "diagnostic_only": True,
            "original": before["trace_sha256"],
            "updated": row["trace_sha256"],
            "first_difference": first,
            "identical_view_pairs": limit + 1,
            "max_change_rad": delta,
            "replayed": row["steps"],
            "passed": bool(passed),
        },
    )
    print(
        "first difference",
        first,
        "delta",
        delta,
        "replayed",
        row["steps"],
        "placed",
        row["placed"],
        "passed",
        bool(passed),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--compare", type=Path)
    opt = p.parse_args()
    if opt.compare:
        compare(opt.compare)
    else:
        episode(CASE, ROOT, setup(), verbose=False)
