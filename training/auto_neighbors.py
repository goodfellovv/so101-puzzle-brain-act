"""One-step action value learning with an extra penalty for a congested first grasp."""

import argparse
import time

import numpy as np
import torch

from brain_act.autonomous import NeighborOpening, load_opening
from brain_act.neural import text_input
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from sim import CUBES
from task import COMMANDS, GOALS
from training.auto_opening import accessible, frame
from training.auto_reference import OUT, scene, setup
from training.neural_priority import SITES


@torch.no_grad()
def train():
    setup()
    begin = time.monotonic()
    old = load_opening(OUT / "u12.pt")
    brain = NeighborOpening()
    for part in ("view", "adapt", "support", "action", "instruction"):
        getattr(brain, part).load_state_dict(getattr(old, part).state_dict())
    # Expected congestion of a pair of visual tokens under positional noise.
    neighbors = torch.zeros(len(SITES), len(SITES))
    for _ in range(16):
        xy = SITES + torch.rand_like(SITES) * 0.008 - 0.004
        neighbors += (torch.cdist(xy, xy) < 0.075).float() / 16
    brain.pair.weight.copy_(neighbors)
    samples = torch.randint(len(SITES), (16384, 4))
    sites = torch.randint(brain.support.embedding_dim, (len(samples), 1))
    costs = brain.support(samples).gather(2, sites[:, None].expand(-1, 4, 1)).squeeze(2)
    contact = neighbors[samples[:, :, None], samples[:, None, :]]
    feature = torch.cat((costs, contact.sum(2), torch.ones_like(sites)), 1)
    target = []
    for i in range(4):
        others = torch.arange(4) != i
        target.append(-costs[:, others].sum(1) - 0.58 * contact[:, i, others].sum(1))
    label = torch.stack(target, 1)
    weights = torch.linalg.lstsq(feature.double(), label.double()).solution
    brain.value.weight.copy_(weights[:-1].T)
    brain.value.bias.copy_(weights[-1])
    print(
        "sampled outcomes",
        label.numel(),
        "maximum deviation",
        float((brain.value(feature[:, :-1]) - label).abs().max()),
        "seconds",
        round(time.monotonic() - begin, 1),
        flush=True,
    )
    torch.save(brain.state_dict(), OUT / "u19.pt")


@torch.inference_mode()
def validate():
    setup()
    begin = time.monotonic()
    brains = [load_opening(OUT / f"{n}.pt") for n in ("u12", "u19")]
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    trials = []
    try:
        for i in range(64):
            scene(env, rig, 318582, i)
            rgb = frame(env)
            fruit = list(COMMANDS)[i % 6]
            predictions = [brain(text_input(COMMANDS[fruit]), rgb) for brain in brains]
            p = np.stack([env.data.body(k).xpos[:2] for k in CUBES])
            row = []
            for piece, face, yaw, cell, site in predictions:
                part = int(piece.argmax())
                assert GOALS[fruit][int(cell.argmax())] == (
                    part,
                    int(face.argmax()),
                    int(yaw.argmax()),
                )
                valid = accessible(p, part, site[0].numpy())
                gap = np.linalg.norm(p[np.arange(4) != part] - p[part], axis=1).min()
                clear = gap >= 0.065
                row.append([part, int(valid), int(clear), int(clear and valid)])
            trials.append(row)
    finally:
        env.close()
    r = np.asarray(trials)
    for name, cases in zip(("u12", "u19"), r.transpose(1, 0, 2)):
        print(
            name,
            "free,spaced,both",
            cases[:, 1:].sum(0),
            "of 64, item counts",
            np.bincount(cases[:, 0], minlength=4),
            flush=True,
        )
    print(
        "changed first item",
        int((r[:, 0, 0] != r[:, 1, 0]).sum()),
        "seconds",
        round(time.monotonic() - begin, 2),
        flush=True,
    )
    if r[:, 1, 1].sum() < 60 or r[:, 1, 3].sum() <= r[:, 0, 3].sum():
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    if p.parse_args().train:
        train()
    else:
        validate()
