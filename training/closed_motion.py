"""Re-render training observations to measure false visual interruptions."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_render import PixelSim
from training.auto_reference import scene
from training.closed_data import DATA, OUT, RandomMount, prepare


@torch.inference_mode()
def collect():
    x = np.load(DATA / "attention.npy")
    split = np.where((x[:-1, 13:] != x[1:, 7:13]).any(1))[0] + 1
    clips = np.split(x, split)
    assert len(clips) == 45
    sim = PixelSim()
    rig = RandomMount(sim)
    remove_tape(sim)
    rows = []
    try:
        for i, clip in enumerate(clips):
            scene(sim, rig, 895244, i)
            rig.vary(895244, i, shifted=i % 2 == 0, train=True)
            last = torch.zeros(1, 3, 80, 106)
            for x in clip:
                sim.data.qpos[sim._joint_qpos] = x[7:13]
                mujoco.mj_forward(sim.model, sim.data)
                rgb = torch.from_numpy(sim.frames(["top"])["top"])
                top = rgb[1::3, 2::3].permute(2, 0, 1)[None].float() / 255
                delta = F.avg_pool2d((top - last).abs(), 6, 3).amax().item()
                rows.append([i, delta])
                last = top
            if (i + 1) % 8 == 0:
                print(i + 1, "clips", len(rows), "observations", flush=True)
    finally:
        sim.close()
    np.save(DATA / "motion.npy", np.array(rows, np.float32))


def split_training():
    samples = np.load(DATA / "motion.npy")
    return [torch.from_numpy(samples[samples[:, 0] == i, 1]) for i in range(45)]


@torch.inference_mode()
def check(model, full=False):
    movement = split_training()
    for stage, clips in zip(
        ["blocked", "pickup", "flip", "release", "late jam", "recovery"],
        np.split(np.arange(45), [2, 10, 18, 28, 29]),
        strict=True,
    ):
        false = []
        for i in clips:
            change = movement[i]
            gate = torch.ones_like(change)
            gate[1] = 0
            x = torch.stack([change, gate], 1)
            y, _ = model(x[None], torch.zeros(1, 12))
            indices = y[0].argmax(1).nonzero().flatten()
            if len(indices):
                false.append([int(i), indices[0].item(), len(indices)])
        print(stage, "signalled", len(false), "of", len(clips), false)
    if full:
        for mode, i in [("fixed", 8), ("mount", 9)]:
            p = Path("outputs/closed") / ("focus-" + mode)
            x = torch.from_numpy(np.load(p / f"changes-{i:02}.npy"))
            x[1:, 1] = x[:-1, 1].clone()
            x[0, 1] = 1
            y, _ = model(x[None], torch.zeros(1, 12))
            active = y[0].argmax(1)
            onsets = torch.where(active[1:] > active[:-1])[0] + 1
            print(
                i,
                "overhead frames",
                len(active),
                "predicted interruptions",
                onsets.tolist(),
            )


def run(name, render, full):
    prepare()
    if render:
        collect()
    check(load(OUT / (name + ".pt")).brain.activity, full)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--render", action="store_true")
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))
