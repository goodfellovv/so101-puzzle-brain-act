"""Generate paired, off-policy joint histories for a sensor-based ACT observer."""

import numpy as np
import torch

from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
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
    passed = True
    try:
        for name, seed in [("train", 326015), ("dev", 175296)]:
            out = DATA / f"u94-{name}.npz"
            data = {}
            result = []
            if not out.exists():
                for i in range(48):
                    for m in (False, True):
                        seq, _, jam = episode(env, act, seed, i, m)
                        data[f"q{i:02d}_{int(m)}"] = seq
                        held = diagnostics(env, 0)[-1]
                        result.append((held, jam, len(seq)))
                    if (i + 1) % 8 == 0:
                        print(name, i + 1, "pairs", flush=True)
                np.savez(
                    out.with_suffix(".tmp.npz"),
                    **data,
                    result=np.array(result).reshape(-1, 2, 3),
                )
                out.with_suffix(".tmp.npz").rename(out)
            with np.load(out) as f:
                totals = f["result"][:, :, :2].sum(0)
            ok = totals[0, 0] >= 46 and not totals[0, 1] and totals[1, 1] >= 10
            passed &= bool(ok)
            print(
                name, "held and jam by group", totals.tolist(), "passed", ok, flush=True
            )
    finally:
        env.close()
    print("both passed", passed, flush=True)


if __name__ == "__main__":
    run()
