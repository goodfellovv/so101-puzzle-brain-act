"""One fixed development stress case, independent of formal evaluation."""

from pathlib import Path

import mujoco
import numpy as np

from brain_act.free_vla import load
from evaluate import run_trial, schedule
from free_layout import layout
from sim import CUBES, Sim
from task import COMMANDS
from training.orientation_sweep import measure
from training.train_brain import ALL


def main():
    actor = load("checkpoints/VLA3C.pt")
    counts = measure(actor.reason, actor.turn.length)
    targets = counts[0].argmax(axis=1)
    expected = counts[0].max(axis=1).sum()
    print("required turns", expected, "held orientations", targets)
    seed, _ = schedule(True)
    fruit = next(iter(COMMANDS))
    sim = Sim(light_render=True)
    try:
        layout(sim, seed, 0, fruit)
        # Measured orientations after the first grasp of each cube in F09dev.log,
        # development episode 00. Rotate only the texture-bearing local axes
        # of each symmetric cube. No modifications after the episode starts.
        for name, old, target in zip(CUBES, [5, 19, 21, 13], targets, strict=True):
            world = sim.data.body(name).xmat.reshape(3, 3)
            rot = world @ ALL[old].T @ ALL[target]
            joint = sim.data.joint(name + "_free")
            mujoco.mju_mat2Quat(joint.qpos[3:], rot.ravel())
            joint.qvel[:] = 0
        mujoco.mj_forward(sim.model, sim.data)
        turns = []

        def trace(obs):
            u = actor(obs)
            if actor.decision[0] == "turn":
                turns.append(int(actor.view))
            return u

        trace.reset = actor.reset
        Path("runs").mkdir(exist_ok=True)
        r = run_trial(sim, trace, fruit, Path("runs/development-long.npz"))
        print(
            "observed",
            len(turns),
            turns,
            "success",
            r["success"],
            "steps",
            r["steps"],
            actor.decision,
        )
        print("cell errors mm", np.round([c["center_error_mm"] for c in r["cells"]], 3))
    finally:
        sim.close()


if __name__ == "__main__":
    main()
