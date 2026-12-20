"""Offline localization, board confirmation and contact diagnostics on paired RGB renders."""

import sys

import mujoco
import numpy as np
import torch

from brain_act.adapted import load as adapted_load
from brain_act.neural import load
from expert.expert import set_state
from pixel_layout import layout, set_cubes
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CUBES
from task import cell_xy
from training.neural_partial import attention
from training.neural_probe import image
from training.robust_data import N55, ROOT, scatter
from training.rollin import diagnostics
from training.train_brain import token

DOMAINS = ("clean", "light", "camera", "both")


def generate():
    s = PixelSim()
    rig = Rig(s)
    labels = []
    views = np.lib.format.open_memmap(
        ROOT / "probe.npy", mode="w+", dtype=np.uint8, shape=(64, 4, 6, 240, 320, 3)
    )
    q = np.load("data/pixel/lattice.npz")["q"]
    states = []
    for part in (0, 8):
        f = np.load(f"data/D04{part}.npz")
        states.extend(zip(f["meta"][:, 0] % 4, f["states"], strict=True))
    rng = np.random.default_rng(576347)
    try:
        layout(s, 71239, 0, "яблоко")
        home = s.data.qpos[:6].copy()
        cells = np.stack([cell_xy(s, j) for j in range(4)])
        for i in range(len(views)):
            p, _, _ = scatter(s, 748452, i)
            s.data.qpos[:6] = home
            for j, name in enumerate(DOMAINS):
                rig.apply(sample(89112, i, name))
                frames = s.frames()
                views[i, j, 0] = frames["top"]
                views[i, j, 1] = frames["wrist"]
            for side, pose in enumerate(q):
                s.data.qpos[:6] = pose
                for j, name in enumerate(DOMAINS):
                    rig.apply(sample(89112, i, name))
                    views[i, j, 2 + side] = s.frames(["wrist"])["wrist"]
            f = i % 6
            ok = rng.random(4) < 0.67
            radius = np.where(
                ok, rng.uniform(0.0, 0.00155, 4), rng.uniform(0.0026, 0.008, 4)
            )
            a = rng.uniform(-np.pi, np.pi, 4)
            s.data.qpos[:6] = home
            set_cubes(
                s,
                cells + radius[:, None] * np.stack([np.cos(a), np.sin(a)], 1),
                [f] * 4,
                rng.uniform(-0.046, 0.046, 4),
            )
            for k in CUBES:
                s.data.joint(k + "_free").qpos[2] = 0.01994
            for j, name in enumerate(DOMAINS):
                rig.apply(sample(89112, i, name))
                views[i, j, 4] = s.frames(["top"])["top"]
            cube, state = states[i]
            set_state(s, state)
            mujoco.mj_forward(s.model, s.data)
            delta, _, rot, _ = diagnostics(s, cube)
            for j, name in enumerate(DOMAINS):
                rig.apply(sample(89112, i, name))
                views[i, j, 5] = s.frames(["wrist"])["wrist"]
            labels.append(np.r_[p.ravel(), ok, token(rot), delta[1]])
            if i % 16 == 15:
                print("probes", i + 1, flush=True)
        views.flush()
        np.save(ROOT / "probe_y.npy", labels)
    finally:
        s.close()


@torch.inference_mode()
def measure(net):
    views = np.load(ROOT / "probe.npy", mmap_mode="r")
    y = np.load(ROOT / "probe_y.npy")
    for j, name in enumerate(DOMAINS):
        errors = []
        for i, view in enumerate(views[:, j]):
            top, wrist, a, b, end, hold = map(image, view.copy())
            if hasattr(net.brain, "adapt"):
                sky = net.brain.adapt
                hand = net.act.adapt
                top, end = sky.correct(torch.cat([top, end]), sky.encode(top)).split(1)
                a, b, hold = hand.correct(
                    torch.cat([a, b, hold]), hand.encode(wrist)
                ).split(1)
            _, _, x = attention(net.brain.view, top[:, None].expand(-1, 2, -1, -1, -1))
            _, _, z = attention(net.act.attention, torch.stack([a, b], 1))
            matches = net.brain.board(end, torch.eye(6)[[i % 6]])[0].numpy()
            logits, shift = net.act.contact.vision(hold[:, :, ::2, ::2])
            p = y[i, :8].reshape(4, 2)
            errors.append(
                np.r_[
                    np.linalg.norm(x[0].numpy() - p, axis=1) * 1000,
                    np.linalg.norm(z[0].numpy() - p, axis=1) * 1000,
                    (matches > 0.72) == y[i, 8:12],
                    int(logits.argmax()) == y[i, 12],
                    abs(float(shift) - y[i, 13]),
                ]
            )
        d = np.stack(errors)
        print(
            name,
            "top / wrist ≤3 mm",
            *((d[:, k : k + 4] < 3).sum() for k in [0, 4]),
            "medians",
            *[np.round(np.median(d[:, k : k + 4]), 2) for k in (0, 4)],
            "board",
            int(d[:, 8:12].sum()),
            "orientation",
            int(d[:, 12].sum()),
            "shift mm p50,p95",
            np.round(np.percentile(d[:, 13], [50, 95]), 3),
            flush=True,
        )


if __name__ == "__main__":
    torch.backends.nnpack.set_flags(False)
    if not (ROOT / "probe_y.npy").exists():
        generate()
    measure(adapted_load(sys.argv[1]) if len(sys.argv) > 1 else load(N55))
