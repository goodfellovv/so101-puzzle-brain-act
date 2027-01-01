"""Reproduce the obstruction study and measure actual physical contact and height."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import CUBES, Sim
from training.kit_data import prepare
from training.rollin import diagnostics
from training.unseen_grip_data import DATA, MODELS
from training.unseen_obstruction import episode


@torch.inference_mode()
def run():
    prepare()
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    act = load(MODELS / "u22.pt").act
    records = []
    try:
        with np.load(DATA / "u92.npz") as saved:
            for i in range(24):
                for m in (False, True):
                    trace, held, jam = episode(env, act, 512739, i, m)
                    np.testing.assert_array_equal(saved[f"q{i:02d}_{int(m)}"], trace)
                    np.testing.assert_array_equal(
                        saved["result"][i, int(m)], [held, jam, len(trace)]
                    )
                    z = env.data.body(CUBES[0]).xpos[2] * 1000
                    ok = diagnostics(env, 0)[-1]
                    records.append([float(z), int(ok)])
                print(i, np.round(records[-2:], 3).tolist(), flush=True)
    finally:
        env.close()
    stats = np.asarray(records).reshape(-1, 2, 2)
    print(
        "contact and lifted",
        stats[:, :, 1].sum(0).tolist(),
        "range mm",
        stats[:, 0, 0].min(),
        stats[:, 0, 0].max(),
        "passed",
        stats[:, 0, 1].sum() >= 22,
    )


if __name__ == "__main__":
    run()
