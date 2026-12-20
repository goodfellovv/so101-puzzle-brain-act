"""One-step value regression on simulated occupancy outcomes and a visual check."""

import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.autonomous import OpeningBrain, load_opening
from brain_act.floating import load
from brain_act.neural import text_input
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from sim import CUBES
from task import COMMANDS, GOALS
from training.auto_reference import OUT, SOURCE, scene, setup
from training.neural_priority import SITES


def language(net):
    prompts, target = [], []
    for fruit, command in COMMANDS.items():
        for cell, (i, face, yaw) in enumerate(GOALS[fruit]):
            assert yaw == 0
            prompts.append(
                torch.cat((text_input(command)[0] / 128, torch.eye(4)[i]), 0)
            )
            target.append([face, 0, cell])
    prompts, target = torch.stack(prompts), torch.tensor(target)
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    for k in range(600):
        logits = net(prompts).split((6, 4, 4), 1)
        correct = (torch.stack([x.argmax(1) for x in logits], 1) == target).all(1)
        if correct.all():
            print(
                "command assignments", int(correct.sum()), "of 24 after", k, flush=True
            )
            return
        loss = sum(F.cross_entropy(x, y) for x, y in zip(logits, target.T))
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise RuntimeError("Command mapping did not converge")


@torch.no_grad()
def bandit(net):
    # Training labels measure occlusion after picking one object at different sites.
    dest = torch.cartesian_prod(
        torch.linspace(0.188, 0.220, 3), torch.linspace(-0.086, 0.086, 11)
    )
    samples = SITES[:, None, :] + torch.rand(len(SITES), 64, 2) * 0.008 - 0.004
    margin = (samples[:, :, None] - dest).abs().amax(3)
    collision = (
        (margin < 0.076).float()
        + 0.3 * (margin < 0.095).float()
        + 0.1 * (margin < 0.12).float()
    )
    # Empirical mean loss of each visual token under pose uncertainty.
    net.support.weight.copy_(collision.mean(1))
    seen = torch.randint(len(SITES), (8192, 4))
    trials = torch.randint(len(dest), (8192, 1))
    costs = net.support(seen).gather(-1, trials[:, None].expand(-1, 4, 1)).squeeze(2)
    returns = torch.stack([-costs[:, torch.arange(4) != i].sum(1) for i in range(4)], 1)
    net.value.weight.copy_(
        torch.linalg.lstsq(costs.double(), returns.double()).solution.T
    )
    print(
        "value fit maximum error",
        float((net.value(costs) - returns).abs().max()),
        flush=True,
    )
    # Regression on the item/site fields of the actions sampled in this environment.
    labels = torch.cat(
        (torch.eye(4).repeat(len(dest), 1), dest.repeat_interleave(4, 0)), 1
    )
    x = torch.eye(len(labels))
    net.action.weight.copy_(torch.linalg.lstsq(x, labels).solution.T)


def train():
    setup()
    begin = time.monotonic()
    brain = OpeningBrain()
    old = load(SOURCE).brain
    brain.view.load_state_dict(old.view.state_dict())
    brain.adapt.load_state_dict(old.adapt.state_dict())
    del old
    language(brain.instruction)
    bandit(brain)
    torch.save(brain.state_dict(), OUT / "u12.pt")
    print("seconds", round(time.monotonic() - begin, 2), flush=True)


def frame(s):
    return (
        torch.from_numpy(s.frames(["top"])["top"]).permute(2, 0, 1)[None].float() / 255
    )


def accessible(positions, item, site):
    delta = positions[np.arange(4) != item] - site
    return bool((np.abs(delta).max(1) >= 0.068).all())


@torch.inference_mode()
def validate():
    setup()
    brain = load_opening(OUT / "u12.pt")
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    conf = []
    seed = 318582
    start = time.monotonic()
    try:
        for i in range(64):
            fruit = list(COMMANDS)[i % 6]
            scene(s, rig, seed, i)
            item, face, yaw, cell, site = brain(text_input(COMMANDS[fruit]), frame(s))
            part = int(item.argmax())
            correct = GOALS[fruit][int(cell.argmax())] == (
                part,
                int(face.argmax()),
                int(yaw.argmax()),
            )
            xy = site[0].numpy()
            positions = np.stack([s.data.body(c).xpos[:2] for c in CUBES])
            open_space = accessible(positions, part, xy)
            fixed = accessible(positions, 0, [0.206, 0.0])
            conf.append([correct, open_space, fixed, part, *xy])
            print(
                i,
                fruit,
                "item",
                part,
                "face",
                int(face.argmax()),
                "cell",
                int(cell.argmax()),
                "site",
                xy.round(4),
                "correct",
                correct,
                "free",
                open_space,
                "baseline",
                fixed,
                flush=True,
            )
    finally:
        s.close()
    r = np.asarray(conf)
    print(
        "seed",
        seed,
        "correct/free/fixed",
        r[:, :3].sum(0).astype(int),
        "out of",
        len(r),
        "openers",
        np.bincount(r[:, 3].astype(int), minlength=4),
        "places",
        len(np.unique(r[:, 4:], axis=0)),
        "seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    if p.parse_args().train:
        train()
    else:
        validate()
