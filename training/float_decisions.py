"""Distil decisions into ACT and check terminal placements with held-out illumination and sites."""

import sys

import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CELL_CENTERS, FACE_NORMALS, FACE_RIGHT
from task import yaw_of
from training.float_chain import cases
from training.float_data import DATA, OUT
from training.float_route import evaluate, improve, incidence, modes, rates
from training.float_teacher import BOUNDS, measure
from training.float_workspace import neighbors
from training.neural_core import fit, hot
from training.neural_probe import image
from training.rollin import diagnostics


@torch.no_grad()
def options(m):
    c, k, j, s = torch.cartesian_prod(
        torch.arange(4), torch.arange(24), torch.arange(2), torch.arange(2)
    ).T
    x = torch.cat([hot(k, 24), hot(c, 4), hot(j, 2), hot(s, 2)], 1)
    pref = m.strategy.effort(x).argmax(-1).numpy().reshape(4, 24, 2, 2)
    assert np.all(pref[:, :, :, 1] != pref[:, :, :, 0])
    return pref[:, :, :, 0].transpose(0, 2, 1).astype(bool)


def train(weighted=False):
    torch.manual_seed(301243)
    controller = load(OUT / "f26.pt")
    m = controller.act
    risk = rates()
    before = modes(m)
    updated = improve(before, risk)
    _, _, base, _ = evaluate(before, risk)
    assert np.array_equal(options(m), base)
    _, _, _, prefer = evaluate(updated, risk)
    if weighted:
        from training.float_trade import trade

        _, updated, prefer = next(row for row in trade(before, risk) if row[0] == 0.025)
    c, k, h = torch.cartesian_prod(torch.arange(4), torch.arange(24), torch.arange(4)).T
    raw = torch.cat([hot(c, 4), hot(k, 24), hot(h, 4)], 1)
    fit(
        m.contact.motor,
        raw,
        torch.tensor(updated.flatten()[:, None]),
        [6],
        steps=1800,
        lr=0.012,
    )
    c, k, j, s = torch.cartesian_prod(
        torch.arange(4), torch.arange(24), torch.arange(2), torch.arange(2)
    ).T
    alt = torch.from_numpy(prefer)[c, j, k]
    features = torch.cat([hot(k, 24), hot(c, 4), hot(j, 2), hot(s, 2)], 1)
    target = (s.bool() ^ alt).long()
    fit(m.strategy.effort, features, target[:, None], [2], steps=1800, lr=0.012)
    assert np.array_equal(modes(m), updated)
    assert np.array_equal(options(m), prefer)
    print(
        "changed alternative choices",
        np.sum(prefer != base),
        "of",
        prefer.size,
        flush=True,
    )
    torch.save(controller.state_dict(), OUT / ("f45.pt" if weighted else "f37.pt"))


@torch.inference_mode()
def validate(version):
    m = load(OUT / f"f{version}.pt").act
    n, end, _, _ = evaluate(modes(m), rates())
    _, alternatives, _ = incidence()
    preference = options(m)
    pool = cases(m)
    lookup = {i: [s for j, s in pool[i // 9] if j == i] for i in range(36)}
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    rows = []
    try:
        for i, (c, k, d, group) in enumerate(np.ndindex(4, 24, 2, 2)):
            selected = alternatives[d, k] if preference[c, d, k] else k
            code = end[c, selected]
            rng = np.random.default_rng([529367, i])
            site = rng.uniform(*BOUNDS)
            jitter = rng.normal(size=(4, 3)) * [0.38, 0.38, 0.012]
            jitter[:, :2] += np.sign(CELL_CENTERS) * 0.46
            options_ = lookup[code]
            state = options_[group * 4 + rng.integers(4)]
            layout(s, 637255, i, "яблоко")
            rig.apply(sample(947738, i))
            ref = m.adapt.encode(image(s.frames(["wrist"])["wrist"]))
            neighbors(s, state, c, site, jitter)
            off, _, r, held = diagnostics(s, c)
            assert held
            face = int(np.argmax(FACE_NORMALS @ r[2]))
            yaw = (code % 3 - 1) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
            raw = image(s.frames(["wrist"])["wrist"])
            inp = m.adapt.correct(raw, ref)[:, :, ::2, ::2]
            shift = m.contact.vision(inp)[1].item()
            z = torch.zeros(1, 6)
            z[0, 0] = shift
            q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)[None]
            pred = (
                m.decoder(
                    torch.eye(64)[22 + code].expand(10, -1),
                    torch.eye(18)[:10],
                    z.expand(10, -1),
                    m.wrist(inp).expand(10, -1),
                    q.expand(10, -1),
                    torch.tensor(site, dtype=torch.float32).expand(10, -1),
                )
                .reshape(-1, 6)
                .numpy()[:156]
            )
            for cmd in np.clip(pred, *s.model.actuator_ctrlrange.T):
                s.step(cmd, render=False, telemetry=False)
            ok, stats = measure(s, c, site, face, yaw)
            other = all(measure(s, j, site, 0, 0)[0] for j in range(c))
            rows.append(
                np.r_[
                    c,
                    k,
                    d,
                    group,
                    code,
                    n[c, selected],
                    *site,
                    off[1],
                    shift,
                    *stats,
                    ok,
                    other,
                    ok and other,
                ]
            )
            if len(rows) % 48 == 0:
                a = np.stack(rows)
                print(
                    "cases",
                    len(a),
                    "ok",
                    int(a[:, -1].sum()),
                    "turns",
                    int(a[:, 5].sum()),
                    flush=True,
                )
                np.save(DATA / f"decisions{version}.npy", a)
    finally:
        s.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    if "--weighted" in sys.argv:
        train(weighted=True)
    elif len(sys.argv) == 1:
        train()
    else:
        validate(int(sys.argv[1]))
