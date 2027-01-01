"""Repeat the isolated correction assay with one alternative teacher."""

from functools import partial

import numpy as np

from floating_scene import remove_tape
from sim import Sim
from training.unseen_two_sides import DATA, demonstration, example, rollout, stats


def run():
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    teacher = partial(demonstration, transverse=True)
    try:
        for seed, n, threshold in [(8128437, 80, 68), (8128439, 128, 109)]:
            records = []
            for i in range(n):
                records.append(rollout(env, example(seed, i), teacher))
            values = stats(records)
            np.save(DATA / f"u160-{n}.npy", values)
            ok = (
                values[:, 2].sum() >= threshold
                and values[:, 3].sum() <= 1
                and not values[:, 4].sum()
            )
            print("U160", seed, "passed", ok, flush=True)
            if not ok:
                return
    finally:
        env.close()


if __name__ == "__main__":
    run()
