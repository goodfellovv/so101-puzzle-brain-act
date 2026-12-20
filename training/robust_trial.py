"""Development only. Exercise the same full control loop on a previously used dev scene."""

import argparse
import json
from pathlib import Path

import torch

from brain_act.adapted import load
from evaluate import apply_conditions, lighting_plan, schedule
from neural_trial import run_trial
from pixel_layout import layout
from pixel_render import PixelSim


def run(weights, index, clean):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    seed, fruits = schedule(True)
    distribution = "robust-clean" if clean else "robust-v1"
    plan = lighting_plan(distribution, seed, len(fruits))
    net = load(weights)
    folder = Path("outputs/robust") / weights.stem / distribution
    folder.mkdir(exist_ok=True, parents=True)
    env = PixelSim()
    try:
        fruit = fruits[index]
        layout(env, seed, index, fruit)
        apply_conditions(env, plan, index)
        spec = plan["conditions"][index]
        print(index, fruit, spec, flush=True)
        result = run_trial(env, net, fruit, folder / f"{index:02}.npz", verbose=True)
        result.update(index=index, seed=seed, conditions=spec)
        (folder / f"{index:02}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            result["steps"],
            result["success"],
            [c["success"] for c in result["cells"]],
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--clean", action="store_true")
    run(**vars(p.parse_args()))
