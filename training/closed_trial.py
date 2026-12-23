"""Development only. Test perturbed camera mounts with the standard control audit."""

import argparse
import json
from pathlib import Path

import torch

from brain_act.floating import load
from evaluate import schedule
from floating_scene import remove_tape
from neural_trial import run_trial
from pixel_layout import layout
from pixel_render import PixelSim
from training.closed_data import OUT, RandomMount, prepare


@torch.inference_mode()
def run(name, index):
    prepare()
    seed, fruits = schedule(True)
    fruit = fruits[index]
    policy = load(OUT / f"{name}.pt")
    directory = Path("outputs/closed") / (name + "-mount")
    directory.mkdir(exist_ok=True, parents=True)
    env = PixelSim()
    remove_tape(env)
    rig = RandomMount(env)
    try:
        key = layout(env, seed, index, fruit)
        spec, offset = rig.vary(seed, index)
        print("fruit", fruit, "mount offsets, mm", offset * 1000)
        row = run_trial(env, policy, fruit, directory / f"{index:02}.npz", verbose=True)
        row.update(
            index=index,
            seed=seed,
            key=key,
            conditions=spec,
            displacement=offset.tolist(),
        )
        (directory / f"{index:02}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n"
        )
        print(
            row["steps"],
            row["site"],
            row["success"],
            [k["success"] for k in row["cells"]],
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("index", type=int)
    run(**vars(p.parse_args()))
