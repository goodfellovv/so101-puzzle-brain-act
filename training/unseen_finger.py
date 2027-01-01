"""One different contact surface and a new check on synthetic isolated corrections."""

import numpy as np

from floating_scene import remove_tape
from sim import Sim
from training.unseen_press import demonstration, scenario, summary, test


def alternate(env, site, c, axis):
    return demonstration(env, site, c, axis, back=True)


def run():
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    try:
        for seed, n in ((81843559, 96), (67791234, 192)):
            records = []
            for i in range(n):
                case = scenario(seed, i)
                row = test(env, case, alternate)
                if seed == 81843559 and (case[1] == 1 or case[0] % 2 == 0):
                    np.testing.assert_array_equal(row, test(env, case))
                records.append(row)
            values = np.array(records)
            summary(values)
            ok = values[:, 3].mean() >= 0.9 and values[:, 4].mean() <= 0.01
            print("U158", seed, "passed", ok, flush=True)
            if not ok:
                return
    finally:
        env.close()


if __name__ == "__main__":
    run()
