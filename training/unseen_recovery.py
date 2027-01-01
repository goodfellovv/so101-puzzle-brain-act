"""One fixed displacement on the development kit. No changes inside either network."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from evaluate import checksum, write
from library_trial import KitTask, arrange
from neural_trial import run_trial
from pixel_layout import NAME, layout
from reference_policy import load
from reference_scene import ReferenceSim, commands, sources
from sim import CUBES
from training.kit_data import prepare
from training.paired_return import CheckScene, ReturnOne
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST
from trio_scene import mix
from verify_neural import replay, require


class Scene(ReturnOne, ReferenceSim):
    pass


SEED, INDEX, LABEL = 83540561, 0, 12
WEIGHT = MODELS / "u14.pt"
BASE = Path("outputs/unseen/u14/00.npz")
FOLDER = Path("outputs/unseen/u17")
KIT = (ARCHIVE, MANIFEST)


def task():
    ids = mix(np.random.default_rng([SEED, INDEX, 6513]), LABEL // 6, 4)
    t = KitTask(LABEL, ids)
    t.command = commands(*KIT)[LABEL]
    return t


def plan():
    row = json.loads(BASE.with_suffix(".json").read_text())
    require(row["trace_sha256"] == checksum(BASE) and row["success"], "bad baseline")
    require(
        row["weights"] == checksum(WEIGHT) and row["sources"] == sources(*KIT),
        "kit changed",
    )
    first = row["decisions"][0][2][0]
    when = next(i for i, _, g in row["decisions"] if g and g[0] != first) + 50
    idx = next(c["body"] for c in row["cards"] if c["part"] == first)
    env = CheckScene(render=False)
    try:
        with np.load(BASE) as file:
            replay(
                env,
                layout,
                SEED,
                None,
                INDEX,
                dict(row, key=NAME),
                file,
                kit_task=task(),
            )
            q = file["qpos"]
            env.data.qpos[:] = q[when]
            mujoco.mj_forward(env.model, env.data)
            stats = task().score(
                env, np.asarray(row["site"]), q[: when + 1], file, row["decisions"]
            )
            require(
                first in stats["placed"],
                "the first piece is missing before the disturbance",
            )
            joint = env.data.joint(CUBES[idx] + "_free")
            before = joint.qpos.copy()
            env.data.qpos[:] = q[0]
            after = joint.qpos.copy()
    finally:
        env.close()
    return {
        "at": when,
        "part": first,
        "body": idx,
        "before": before.tolist(),
        "after": after.tolist(),
        "distance_mm": float(np.linalg.norm(after[:2] - before[:2]) * 1000),
        "weights": checksum(WEIGHT),
        "control": checksum(BASE),
    }


@torch.inference_mode()
def run():
    prepare()
    FOLDER.mkdir(exist_ok=False, parents=True)
    job = plan()
    write(FOLDER / "intervention.json", job)
    print("displacement", job["distance_mm"], "at", job["at"], flush=True)
    file = FOLDER / "00.npz"
    env = Scene(*KIT)
    try:
        target, spec, shift = arrange(env, SEED, INDEX, LABEL, 4)
        target.command = task().command
        env.install(job)
        row = run_trial(env, load(WEIGHT), None, file, kit_task=target, verbose=True)
        row.update(
            seed=SEED,
            index=INDEX,
            label=LABEL,
            count=4,
            conditions=spec,
            displacement=shift,
            collections=3,
            sources=sources(*KIT),
            weights=checksum(WEIGHT),
            trace_sha256=checksum(file),
        )
        write(file.with_suffix(".json"), row)
    finally:
        env.close()
    check(job)


def check(job):
    file = FOLDER / "00.npz"
    row = json.loads(file.with_suffix(".json").read_text())
    require(
        checksum(file) == row["trace_sha256"] and checksum(BASE) == job["control"],
        "record changed",
    )
    at = job["at"]
    env = CheckScene(render=False)
    try:
        env.install(job)
        with np.load(file) as trace, np.load(BASE) as control:
            for k in ("sha256", "raw", "qpos", "action"):
                np.testing.assert_array_equal(trace[k][:at], control[k][:at])
            require(
                trace["sha256"][at, 0] != control["sha256"][at, 0], "no sensor change"
            )
            hit = replay(
                env,
                layout,
                SEED,
                None,
                INDEX,
                dict(row, key=NAME),
                trace,
                kit_task=task(),
            )
        selected = [
            i for i, _, g in row["decisions"] if g and i >= at and g[0] == job["part"]
        ]
        result = {
            "seed": SEED,
            "matched_prefix": at,
            "selected_again": selected,
            "placed": row["placed"],
            "stopped": row["stopped"],
            "steps": row["steps"],
            "recovered": bool(selected and hit),
        }
        print(result, flush=True)
        write(FOLDER / "verified.json", result)
    finally:
        env.close()


if __name__ == "__main__":
    run()
