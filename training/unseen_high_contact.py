"""Reconstruct collision contacts for the exceptional held-out lift, post-run only."""

import json
from pathlib import Path

import mujoco
import numpy as np

from expert.kinematics import has_grasp
from sim import CUBES, Sim


def check():
    (src,) = Path("outputs/unseen/u140").glob("acceptance-*/02.npz")
    with np.load(src) as z:
        qpos = z["qpos"]
        sent = z["action"]
        assert (
            len(z["raw"]) == len(sent) + 1
            and json.loads(src.with_suffix(".json").read_text())["stopped"]
        )
        raw = z["raw"][:-1].astype(float)
    heights = qpos[:, 6:].reshape(-1, 4, 7)[:, :, 2]
    peak, index = np.unravel_index(heights.argmax(), heights.shape)
    times = np.flatnonzero(heights[:, index] > 0.18)
    sim = Sim(render=False, light_render=True)
    try:
        np.testing.assert_array_equal(
            np.clip(raw, *sim.model.actuator_ctrlrange[sim._actuators].T), sent
        )
        held = []
        for t in range(int(times.min()) - 3, int(times.max()) + 4):
            sim.data.qpos[:] = qpos[t]
            mujoco.mj_forward(sim.model, sim.data)
            obj = sim.data.body(CUBES[index])
            np.testing.assert_allclose(obj.xpos[2], heights[t, index])
            if has_grasp(sim, obj):
                held.append(t)
        start = times[0]
        open_t = int(
            np.flatnonzero((sent[:, 5] > 0.4) & (np.arange(len(sent)) >= start))[0]
        )
        before = times[times < open_t]
        actual = np.isin(before, held)
        print(
            "peak",
            peak,
            "z mm",
            round(heights[peak, index] * 1e3, 2),
            "body",
            index,
            "jaw at peak",
            round(qpos[peak, 5], 4),
        )
        print(
            "high",
            times[0],
            times[-1],
            "opening command",
            open_t,
            round(sent[open_t, 5], 4),
        )
        print(
            "both before opening",
            int(actual.sum()),
            "/",
            len(before),
            "at peak",
            peak in held,
            "last held",
            max(held, default=None),
        )
        print("confirmed", bool(peak in held and len(before) and actual.mean() >= 0.8))
    finally:
        sim.close()
    prior = json.loads(Path("experiments/unseen/u110/contacts.json").read_text())
    print("U110 prior record", max(prior["checks"], key=lambda r: r["peak_held_mm"]))


if __name__ == "__main__":
    check()
