"""Physics-reward learning for gripper opening, using offline holding states only."""

import time

import mujoco
import numpy as np
import torch

from brain_act.autonomous import load_orient, load_release
from expert.expert import get_state, set_state
from sim import CELL_CENTERS, CUBES, Sim
from training.auto_reference import OUT, angles, setup, step
from training.auto_soft import fit_jaw
from training.rollin import diagnostics


def collect(s, m, rng, n):
    d = np.load("data/D040.npz")
    trials = []
    for (key, g, h), state in zip(d["meta"], d["states"], strict=True):
        if g == 9 or h != 9:
            continue
        c, grip = int(key) % 4, int(g) + 1
        site = rng.uniform([0.188, -0.086], [0.220, 0.086])
        set_state(s, state)
        for i, k in enumerate(CUBES):
            if i != c:
                s.data.joint(k + "_free").qpos[:2] = [0.46, 0.08 * i]
        mujoco.mj_forward(s.model, s.data)
        delta, _, _, held = diagnostics(s, c)
        if not held:
            continue
        z = torch.tensor([[*site, delta[1]]], dtype=torch.float32)
        f = torch.cat((torch.ones(1, 1), z[:, 2:], m.location(z)), 1)
        seq = m.poses(
            torch.eye(36)[c * 9 + grip * 3 : c * 9 + grip * 3 + 3], f.expand(3, -1)
        ).unflatten(1, (-1, 6))
        valid = torch.where(seq[:, n - 1, 3] > 1)[0].numpy()
        if not len(valid):
            continue
        poses = seq[int(rng.choice(valid))]
        # Roll in with the trained model up to first contact, preserving physical slip.
        focus, target, prev, _ = m.initial(angles(s))
        for _ in range(260):
            q = angles(s)
            raw, _ = m.track(focus, target, q, prev)
            focus = raw.softmax(1)
            if int(focus.argmax()) == n:
                trials.append((get_state(s), c, site, poses, prev))
                break
            target = focus @ poses
            a = m.motor(focus, target, q, torch.tensor([[-6.0, 6.0, -6.0]]))
            step(s, a)
            prev = q
        if len(trials) == 8:
            break
    return trials


@torch.no_grad()
def train():
    setup()
    begin = time.monotonic()
    m = load_release(OUT / "u13.pt")
    calibration = load_orient(OUT / "u15.pt").motor.appearance
    m.motor.appearance.load_state_dict(calibration.state_dict())
    s = Sim(render=False, light_render=True)
    jaw = m.track.finger.weight[0]
    opening = int(torch.where((jaw[1:] > jaw[:-1] + 0.04) & (jaw[1:] < 1))[0][0]) + 1
    choices = [0.99, 1 / 9, 0.04, 0.06, 0.08, 0.14, 0.18, 0.25, 0.36]
    try:
        cases = collect(s, m, np.random.default_rng(815490), opening)
        print("training holds", len(cases), "opening query", opening, flush=True)
        assert len(cases) == 8
        rewards = []
        for rate in choices:
            errors = []
            for frozen, c, site, poses, previous in cases:
                set_state(s, frozen)
                focus = torch.eye(len(jaw))[[opening]]
                target = focus @ poses
                for _ in range(135):
                    q = angles(s)
                    dist = (q[:, :5] - target[:, :5]).abs().amax(1, True)
                    k = m.motor.speed(torch.cat((focus, dist), 1)).sigmoid()
                    if int(focus.argmax()) == opening:
                        k[0, 1] = rate
                    a = m.motor.project(k, target, q, torch.tensor([[-6.0, 6.0, -6.0]]))
                    step(s, a)
                    raw, _ = m.track(focus, target, angles(s), q)
                    focus = raw.softmax(1)
                    target = focus @ poses
                    if int(focus.argmax()) > opening + 1:
                        break
                error = (
                    np.linalg.norm(
                        s.data.body(CUBES[c]).xpos[:2] - site - CELL_CENTERS[c]
                    )
                    * 1000
                )
                errors.append(error if int(focus.argmax()) > opening + 1 else 50.0)
            success = int(np.sum(np.array(errors) <= 2.0))
            rewards.append((success, -float(np.mean(errors))))
            print(
                "rate",
                round(rate, 4),
                "under 2 mm",
                success,
                "mean mm",
                round(-rewards[-1][1], 3),
                flush=True,
            )
        best = max(range(len(choices)), key=rewards.__getitem__)
        fraction = torch.ones_like(jaw)
        fraction[opening] = choices[best]
        fit_jaw(m, fraction)
        print(
            "selected",
            choices[best],
            "elapsed",
            round(time.monotonic() - begin, 2),
            flush=True,
        )
        torch.save(m.state_dict(), OUT / "u16.pt")
    finally:
        s.close()


if __name__ == "__main__":
    train()
