"""Run a development assembly in an unmarked scene with no commanded site."""

import argparse
import json
from pathlib import Path

import torch

from brain_act.floating import load
from evaluate import apply_conditions, lighting_plan, schedule
from neural_trial import run_trial
from pixel_layout import layout
from pixel_render import PixelSim


def run(weights, index):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    seed, fruits = schedule(True)
    fruit = fruits[index]
    policy = load(weights)
    env = PixelSim()
    folder = Path("outputs/float") / weights.stem
    folder.mkdir(exist_ok=True, parents=True)
    plan = dict(
        distribution="floating-v1",
        seed=str(seed),
        fruits=fruits,
        **lighting_plan("floating-v1", seed, 10),
    )
    try:
        layout(env, seed, index, fruit)
        apply_conditions(env, plan, index)
        result = run_trial(env, policy, fruit, folder / f"{index:02}.npz", verbose=True)
        result.update(index=index, seed=seed, conditions=plan["conditions"][index])
        (folder / f"{index:02}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            result["steps"],
            result["site"],
            result["success"],
            [k["success"] for k in result["cells"]],
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("index", type=int)
    run(**vars(p.parse_args()))
