"""Measure physical outcomes against different partial puzzles for offline RL."""

import itertools
import time

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_render import PixelSim
from sim import CELL_CENTERS, CUBES, FACE_NORMALS, FACE_RIGHT
from task import yaw_of
from training.auto_reference import SOURCE, image, scene
from training.closed_data import DATA, OUT, RandomMount, prepare
from training.closed_value import bellman
from training.float_dynamics import states
from training.float_route import evaluate, incidence, rates
from training.float_teacher import BOUNDS, measure, populate
from training.rollin import diagnostics


def distribution(feedback=None):
    values, alt = bellman(feedback=feedback)
    end = evaluate(values.argmax(-1), rates())[1]
    variants = incidence()[1]
    return np.where(alt, end[:, variants], end[:, None, :]).reshape(4, -1)


def report(rows):
    x = np.asarray(rows)
    cost = np.zeros((4, 16))
    for c in range(4):
        for bits in range(16):
            vals = x[(x[:, 0] == c) & (x[:, 1] == bits)]
            if len(vals):
                cost[c, bits] = 1 - vals[:, -1].mean()
    orders = []
    for p in itertools.permutations(range(4)):
        loss = np.mean([cost[j, sum(1 << k for k in p[:i])] for i, j in enumerate(p)])
        orders.append((float(loss), p))
    print(
        "best/worst",
        min(orders),
        max(orders),
        "total",
        int(x[:, -1].sum()),
        "/",
        len(x),
    )
    print("loss", cost.round(3))
    return cost


@torch.no_grad()
def collect():
    prepare()
    net = load(SOURCE).act
    net.adapt.load_state_dict(torch.load(OUT / "wrist.pt", weights_only=True))
    dec = net.decoder
    h = dec.expand(
        dec.decode(
            torch.eye(64)[22:58].repeat_interleave(10, 0),
            torch.eye(18)[:10].repeat(36, 1),
        )
    )
    w = dec.commands(h.double()).reshape(36, 160, 6, 146)[
        :, :156, :, [0, 1, *range(90, 146)]
    ]
    options = distribution()
    pool = list(states())
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    seed = 386057
    rows = []
    start = time.monotonic()
    try:
        for i, (rep, c, b) in enumerate(
            itertools.product(range(6), range(4), range(8))
        ):
            mask = b % (1 << c) + (b // (1 << c) << (c + 1))
            rng = np.random.default_rng([seed, i])
            code = rng.choice(options[c])
            choices = [z for j, g, z in pool if j == c and g == (code // 3) % 3]
            state = choices[rng.integers(len(choices))]
            site = rng.uniform(*BOUNDS)
            jitter = rng.normal(size=(4, 3)) * [0.38, 0.38, 0.012]
            jitter[:, :2] += np.sign(CELL_CENTERS) * 0.46
            scene(s, rig, seed, i)
            rig.vary(seed, i, i % 2 == 0)
            ref = net.adapt.encode(image(s))
            populate(s, state, c, site)
            others = []
            for j in range(4):
                if j == c:
                    continue
                q = s.data.joint(CUBES[j] + "_free").qpos
                q[:2] = [0.5, 0.09 * j]
                if mask & (1 << j):
                    others.append(j)
                    q[:2] = site + CELL_CENTERS[j] + jitter[j, :2] * 0.001
                    q[3:] = [np.cos(jitter[j, 2] / 2), 0, 0, np.sin(jitter[j, 2] / 2)]
            mujoco.mj_forward(s.model, s.data)
            _, _, r, held = diagnostics(s, c)
            assert held
            face = int(np.argmax(FACE_NORMALS @ r[2]))
            yaw = (code % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
            rgb = net.adapt.correct(image(s), ref)[:, :, ::2, ::2]
            shift = net.contact.vision(rgb)[1].item()
            z = torch.tensor([[*site, shift]], dtype=torch.float32)
            x = torch.cat([torch.tensor([[1.0, shift]]), dec.location(z)], 1)
            pred = (w[code] @ x.double().T).squeeze(-1).float().numpy()
            for u in np.clip(pred, *s.model.actuator_ctrlrange.T):
                s.step(u, render=False, telemetry=False)
            ok, stats = measure(s, c, site, face, yaw)
            safe = all(measure(s, j, site, 0, 0)[0] for j in others)
            rows.append(np.r_[c, mask, code, site, stats, ok, safe, safe and ok])
            if (i + 1) % 16 == 0:
                print(
                    i + 1,
                    "kept",
                    int(np.sum(np.array(rows)[:, -1])),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                np.save(DATA / "order.npy", rows)
        report(rows)
    finally:
        s.close()


if __name__ == "__main__":
    collect()
