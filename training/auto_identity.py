"""Offline curriculum of wrist images and independent object-identity validation."""

import argparse
import time
from copy import deepcopy

import mujoco
import numpy as np
import torch

from brain_act.autonomous import load_orient
from floating_scene import remove_tape
from pixel_layout import sample
from pixel_render import PixelSim
from robust_scene import Rig
from sim import CUBES
from training.auto_chain import request
from training.auto_reference import DATA, OUT, angles, image, scene, setup, step
from training.neural_priority import SITES


@torch.no_grad()
def observe(net, env, rig):
    scene(env, rig, 706843, 0)
    state = net.initial(angles(env))
    poses = []
    for _ in range(110):
        q = angles(env)
        w = image(env)
        old = state[5]
        action, _, state = net(w, q, request(0), state)
        diff = (state[5] - old).abs().mean((2, 3, 4))
        if diff.max() > 0.05:
            poses.append(q[0].numpy().copy())
        if len(poses) == 2:
            break
        step(env, action)
    assert len(poses) == 2
    print("poses from student", np.round(poses, 4), flush=True)
    return poses


@torch.no_grad()
def collect():
    setup()
    begin = time.monotonic()
    net = load_orient(OUT / "u15.pt")
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    rows = []
    try:
        poses = observe(net, env, rig)
        j = 0
        for i in range(304):
            if i < 240:
                seed = 706844
                if i >= 96:
                    while True:
                        p = sample(seed, j)[0]
                        distances = np.linalg.norm(
                            p[:, None] - p[None, :], axis=2
                        ) + np.eye(4)
                        if distances.min() < 0.065:
                            break
                        j += 1
                index = j
                j += 1
            else:
                seed = 318585
                index = i - 240
            scene(env, rig, seed, index)
            ref = net.adapt.encode(image(env))
            views = []
            for q in poses:
                env.data.qpos[:6] = q
                mujoco.mj_forward(env.model, env.data)
                views.append(net.adapt.correct(image(env), ref))
            x = (net.attention.fuse(torch.stack(views, 1)) - 0.55) * 3
            crops = []
            hook = net.attention.identify.register_forward_pre_hook(
                lambda module, args, dest=crops: dest.append(args[0])
            )
            _, ix, h, _ = net.attention.candidates(x)
            hook.remove()
            # Physics labels are used only to assign training targets and score predictions.
            xy = torch.tensor(
                np.stack([env.data.body(k).xpos[:2] for k in CUBES]),
                dtype=torch.float32,
            )
            proposal = SITES[ix] + 0.008 * h[:, :, 1:3]
            rows.append((crops[0][0], h[0, :, 0], proposal[0], xy))
            if (i + 1) % 48 == 0:
                print(
                    "examples",
                    i + 1,
                    "s",
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
    finally:
        env.close()
    torch.save(tuple(torch.stack(v) for v in zip(*rows)), DATA / "identity.pt")
    print("total", len(rows), "s", round(time.monotonic() - begin, 1), flush=True)


def scores(raw, base):
    evidence = raw.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
    return (base[:, None] + 3 * evidence.transpose(1, 2)) * 8


@torch.no_grad()
def report(net, inputs):
    crops, confidence, proposal, xy = inputs
    logits = scores(net(crops), confidence)
    output = logits.softmax(-1) @ proposal
    err = (output - xy).norm(dim=-1) * 1000
    ok = err < 10
    print(
        "correct",
        int(ok.sum()),
        "/",
        ok.numel(),
        "scenes",
        int(ok.all(1).sum()),
        "/",
        len(ok),
        "mean mm",
        round(float(err.mean()), 3),
        flush=True,
    )
    return int(ok.sum()), int(ok.all(1).sum())


def train():
    setup()
    start = time.monotonic()
    m = load_orient(OUT / "u15.pt")
    old = deepcopy(m.attention.identify)
    student = m.attention.identify
    data = torch.load(DATA / "identity.pt", weights_only=True)
    train = [v[:240] for v in data]
    x, base, proposal, xy = train
    with torch.no_grad():
        d = torch.cdist(xy, proposal)
        valid = d < 0.010
        soft = (base[:, None] * 8).masked_fill(~valid, -1e4).softmax(-1)
        reference = old(x).softmax(-1)
        truth = soft * valid.any(-1, True)
    optim = torch.optim.AdamW(student.parameters(), lr=0.00015)
    for k in range(360):
        ids = torch.randint(96 if k < 60 else 240, (16,))
        raw = student(x[ids])
        logits = scores(raw, base[ids])
        fit = -(logits.log_softmax(2) * truth[ids]).sum(-1).mean()
        anchor = -(raw.log_softmax(-1) * reference[ids]).sum(-1).mean()
        loss = fit + 0.38 * anchor
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optim.step()
    torch.save(m.state_dict(), OUT / "u18.pt")
    test = [v[240:] for v in data]
    print("training seconds", round(time.monotonic() - start, 1), flush=True)
    print("U15 validation", flush=True)
    report(old, test)
    print("U18 validation", flush=True)
    report(student, test)


@torch.inference_mode()
def diagnose():
    """Evaluate the same wrist evidence for both models, only after training."""
    setup()
    env = PixelSim()
    remove_tape(env)
    rig = Rig(env)
    try:
        scene(env, rig, 318583, 0)
        goal = torch.cat((torch.eye(4)[[2]], torch.eye(6)[[0]], torch.eye(4)[[2]]), 1)
        base = load_orient(OUT / "u15.pt")
        hidden = base.initial(angles(env))
        for t in range(52):
            action, _, hidden = base(image(env), angles(env), goal, hidden)
            if t < 51:
                step(env, action)
        xy = np.stack([env.data.body(k).xpos[:2] for k in CUBES])
        print("U17 episode 0, tick 51. Offline labels only, mm", np.round(xy * 1000, 2))
        for name in ("u15", "u18"):
            net = load_orient(OUT / f"{name}.pt")
            att, ix, h, _ = net.attention(hidden[5])
            out = (att @ (SITES[ix] + 0.008 * h[:, :, 1:3]))[0].numpy()
            print(name, "visual attention in mm", (out * 1000).round(2))
            print(
                name,
                "distances to intended items in mm",
                (np.linalg.norm(out - xy, axis=1) * 1000).round(2),
            )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true")
    p.add_argument("--diagnose", action="store_true")
    args = p.parse_args()
    if args.diagnose:
        diagnose()
    elif args.collect:
        collect()
    else:
        train()
