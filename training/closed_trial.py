"""Development only. Test perturbed camera mounts with the standard control audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import load
from evaluate import schedule
from floating_scene import remove_tape
from neural_trial import run_trial
from pixel_layout import layout
from pixel_render import PixelSim
from training.closed_data import OUT, RandomMount, prepare


@torch.inference_mode()
def run(name, index, fixed_mount=False, measure=False, scene_seed=None):
    prepare()
    seed, fruits = schedule(True)
    if scene_seed is not None:
        seed = scene_seed
    fruit = fruits[index]
    policy = load(OUT / f"{name}.pt")
    suffix = "-fixed" if fixed_mount else "-mount"
    if scene_seed is not None:
        suffix += f"-{seed}"
    directory = Path("outputs/closed") / (name + suffix)
    directory.mkdir(exist_ok=True, parents=True)
    env = PixelSim()
    remove_tape(env)
    rig = RandomMount(env)
    last = torch.zeros(1, 3, 80, 106)
    changes = []

    def record(module, inputs, outputs):
        nonlocal last
        top = inputs[1][:, :, 1::3, 2::3]
        diff = (top - last).abs()
        delta = F.avg_pool2d(diff, 6, 3).amax().item()
        changes.append([delta, outputs[3].item()])
        last = top.clone()

    handle = policy.brain.register_forward_hook(record) if measure else None
    try:
        key = layout(env, seed, index, fruit)
        spec, offset = rig.vary(seed, index, shifted=not fixed_mount)
        print("fruit", fruit, "mount offsets, mm", offset * 1000)
        row = run_trial(env, policy, fruit, directory / f"{index:02}.npz", verbose=True)
        if measure:
            assert len(changes) == row["audit"]["cameras"]
            np.save(directory / f"changes-{index:02}.npy", np.asarray(changes, "f"))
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
        if handle is not None:
            handle.remove()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("index", type=int)
    p.add_argument("--fixed-mount", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--scene-seed", type=int)
    run(**vars(p.parse_args()))
