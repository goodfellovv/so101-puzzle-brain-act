"""One controlled disturbance in MuJoCo. No access to policy state or actions."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from evaluate import checksum, write
from library_scene import LibrarySim
from library_trial import PILOTS, arrange
from neural_trial import run_trial
from sim import CUBES
from training.kit_data import OUT, prepare

AT = 940
BODY = 3
SEED = 493816


class Disturbance(LibrarySim):
    def arm_intervention(self, separate):
        self.counter = 0
        self.joint = self.data.joint(CUBES[BODY] + "_free")
        self.before = self.joint.qpos.copy()
        if separate:
            self.before[:2] = [0.230, -0.110]

    def advance(self, **kw):
        super().advance(**kw)
        self.counter += 1
        if self.counter == AT:
            self.move_mm = float(
                1000 * np.linalg.norm(self.joint.qpos[:2] - self.before[:2])
            )
            self.joint.qpos[:] = self.before
            self.joint.qvel[:] = 0
            mujoco.mj_forward(self.model, self.data)
            print("external change", AT, "body", BODY, "mm", self.move_mm, flush=True)


@torch.inference_mode()
def main(separate, model="k07"):
    prepare()
    index, part, run = {"k07": (1, 3, "k12"), "k22": (0, 0, "k26")}[model]
    root = Path("outputs/library")
    folder = root / (run + ("b" if separate else ""))
    folder.mkdir(exist_ok=True, parents=True)
    label, count = PILOTS[index]
    policy = load(OUT / (model + ".pt"))
    reference = root / model / f"{index:02}.npz"
    control = json.loads(reference.with_suffix(".json").read_text())
    if not control["success"] or (
        "trace_sha256" in control and control["trace_sha256"] != checksum(reference)
    ):
        raise ValueError("Missing or invalid successful baseline")
    env = Disturbance()
    path = folder / f"{index:02}.npz"
    try:
        task, spec, shift = arrange(env, SEED, index, label, count)
        assert task.ids[BODY] == part + 4
        env.arm_intervention(separate)
        row = run_trial(env, policy, None, path, kit_task=task, verbose=True)
        row.update(
            seed=SEED,
            index=index,
            label=label,
            count=count,
            conditions=spec,
            displacement=shift,
            trace_sha256=checksum(path),
        )
        with np.load(reference) as baseline, np.load(path) as test:
            for name in ("sha256", "raw", "qpos", "action"):
                np.testing.assert_array_equal(baseline[name][:AT], test[name][:AT])
            assert test["sha256"][AT, 0] != baseline["sha256"][AT, 0]
        repeated = [t for t, _, g in row["decisions"] if t >= AT and g and g[0] == part]
        row.update(
            external={
                "at": AT,
                "separate": separate,
                "body": BODY,
                "distance_mm": env.move_mm,
                "baseline": checksum(reference),
                "requested_again": repeated,
            }
        )
        write(path.with_suffix(".json"), row)
        print(
            json.dumps(row["external"]),
            "success",
            row["success"],
            "repaired",
            bool(repeated and row["success"]),
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--model", default="k07", choices=("k07", "k22"))
    args = parser.parse_args()
    main(args.separate, args.model)
