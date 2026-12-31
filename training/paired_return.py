"""One fixed physical disturbance, outside the two networks and outside acceptance."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from evaluate import checksum, write
from library_trial import DOG_PILOTS, KitTask, arrange
from neural_trial import run_trial
from pixel_layout import NAME, layout
from sim import CUBES, Sim
from training.kit_data import OUT, prepare
from trio_scene import TrioSim, mix
from verify_neural import replay, require

INDEX, SEED = 1, 841610
WEIGHTS = OUT / "k62.pt"
REFERENCE = Path("outputs/library/k62/01.npz")
FOLDER = Path("outputs/library/k65")
LABEL, COUNT = DOG_PILOTS[INDEX]


class ReturnOne:
    """The actuator interface is unchanged. The environment is disturbed exactly once."""

    plan = None

    def advance(self, **kw):
        super().advance(**kw)
        if self.plan is None:
            return
        self.counter += 1
        if self.counter == self.plan["at"]:
            joint = self.data.joint(CUBES[self.plan["body"]] + "_free")
            np.testing.assert_array_equal(joint.qpos, self.plan["before"])
            joint.qpos[:] = self.plan["after"]
            joint.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)

    def install(self, plan):
        self.counter = 0
        self.plan = plan


class PairedScene(ReturnOne, TrioSim):
    pass


class CheckScene(ReturnOne, Sim):
    pass


def kit():
    return KitTask(
        LABEL, mix(np.random.default_rng([SEED, INDEX, 6513]), LABEL // 6, COUNT)
    )


def schedule():
    baseline = json.loads(REFERENCE.with_suffix(".json").read_text())
    require(
        checksum(WEIGHTS)
        == "4d3587fa1a119f776f40429449f3781e8dc32c65150f66458d000950c94ea905",
        "weights changed",
    )
    require(
        baseline["trace_sha256"] == checksum(REFERENCE) and baseline["success"],
        "control must pass",
    )
    first = baseline["decisions"][0][2][0]
    at = next(t for t, _, g in baseline["decisions"] if g and g[0] != first) + 50
    body = next(
        c["body"] for c in baseline["cards"] if c["wanted"] and c["part"] == first
    )
    env = CheckScene(render=False)
    try:
        with np.load(REFERENCE) as log:
            replay(
                env,
                layout,
                SEED,
                None,
                INDEX,
                dict(baseline, key=NAME),
                log,
                kit_task=kit(),
            )
            q = log["qpos"]
            env.data.qpos[:] = q[at]
            mujoco.mj_forward(env.model, env.data)
            score = kit().score(
                env,
                np.asarray(baseline["site"]),
                q[: at + 1],
                log,
                baseline["decisions"],
            )
            require(first in score["placed"], "the first part is not in place")
            joint = env.data.joint(CUBES[body] + "_free")
            before = joint.qpos.copy()
            env.data.qpos[:] = q[0]
            after = joint.qpos.copy()
    finally:
        env.close()
    return {
        "at": at,
        "body": body,
        "part": first,
        "before": before.tolist(),
        "after": after.tolist(),
        "distance_mm": float(np.linalg.norm(after[:2] - before[:2]) * 1000),
        "baseline": checksum(REFERENCE),
        "weights": checksum(WEIGHTS),
    }


@torch.inference_mode()
def trial(plan, *, folder=FOLDER, net=None):
    if net is None:
        net = load(WEIGHTS)
    sim = PairedScene()
    try:
        task, spec, shift = arrange(sim, SEED, INDEX, LABEL, COUNT)
        sim.install(plan)
        path = folder / "01.npz"
        row = run_trial(sim, net, None, path, kit_task=task, verbose=True)
        row.update(
            seed=SEED,
            index=INDEX,
            label=LABEL,
            count=COUNT,
            conditions=spec,
            displacement=shift,
            collections=3,
            trace_sha256=checksum(path),
        )
        write(path.with_suffix(".json"), row)
    finally:
        sim.close()


def verify(plan, *, folder=FOLDER, reference=REFERENCE):
    path = folder / "01.npz"
    row = json.loads(path.with_suffix(".json").read_text())
    require(
        row["trace_sha256"] == checksum(path)
        and plan["baseline"] == checksum(reference),
        "record mismatch",
    )
    at = plan["at"]
    sim = CheckScene(render=False)
    sim.install(plan)
    try:
        with np.load(reference) as base, np.load(path) as test:
            for name in ("sha256", "raw", "qpos", "action"):
                np.testing.assert_array_equal(base[name][:at], test[name][:at])
            require(base["sha256"][at, 0] != test["sha256"][at, 0], "no image change")
            replay(
                sim,
                layout,
                SEED,
                None,
                INDEX,
                dict(row, key=NAME),
                test,
                kit_task=kit(),
            )
    finally:
        sim.close()
    again = [
        t for t, _, g in row["decisions"] if t >= at and g and g[0] == plan["part"]
    ]
    report = {
        "controlled_frames": at,
        "distance_mm": plan["distance_mm"],
        "requested_again": again,
        "recovered": bool(again and row["success"]),
        "commands": row["steps"],
        "placed": row["placed"],
        "others_untouched": row["others_untouched"],
    }
    write(folder / "verified.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    prepare()
    FOLDER.mkdir(parents=True, exist_ok=False)
    plan = schedule()
    print(plan, flush=True)
    write(FOLDER / "intervention.json", plan)
    trial(plan)
    verify(plan)
