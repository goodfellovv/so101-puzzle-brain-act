"""Fit colour responses from same-pose, different-illumination development pairs."""

import sys

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.adapted import FlexibleController
from expert.expert import set_state
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from training.robust_data import ROOT, C, scatter


def collect(n=384):
    s = PixelSim()
    rig = Rig(s)
    poses = np.load("data/pixel/lattice.npz")["q"]
    rng = np.random.default_rng(746234)
    states = np.load("data/D040.npz")["states"]
    x = []
    home_colors = []
    try:
        layout(s, 374716, 0, "яблоко")
        home = s.data.qpos[:6].copy()
        for i in range(n):
            scatter(s, 593241, i)
            s.data.qpos[:6] = home
            spec = sample(692211, i, "light")
            rig.apply(spec)
            frames = s.frames()
            views = []
            home_colors.append(
                [
                    frames["top"][88:152, 296:308].mean((0, 1)),
                    frames["wrist"][14:56, 60:115].mean((0, 1)),
                ]
            )
            rig.apply(sample(692211, i, "clean"))
            views.append((frames["top"], s.frames(["top"])["top"]))
            if i % 4 == 0:
                set_state(s, states[i % len(states)])
            else:
                s.data.qpos[:6] = poses[i % 2]
                mujoco.mj_forward(s.model, s.data)
            ref = s.frames(["wrist"])["wrist"]
            rig.apply(spec)
            views.append((s.frames(["wrist"])["wrist"], ref))
            rows = []
            for changed, clean in views:
                pair = np.stack([changed, clean], -2).reshape(-1, 2, 3)
                # Balance different colours in the simulated training images.
                _, idx = np.unique(
                    pair[:, 1].astype(int) // 16, axis=0, return_index=True
                )
                chosen = np.r_[rng.choice(idx, 1536), rng.integers(len(pair), size=512)]
                rows.append(pair[chosen])
            x.append(rows)
            if (i + 1) % 64 == 0:
                print("paired", i + 1, flush=True)
    finally:
        s.close()
    torch.save(
        (torch.tensor(np.stack(x)), torch.tensor(np.array(home_colors)).float()),
        ROOT / "colors.pt",
    )


def train():
    torch.manual_seed(653774)
    net = FlexibleController()
    delta = net.load_state_dict(
        torch.load(C / "a02.pt", weights_only=True), strict=False, assign=True
    )
    assert not delta.unexpected_keys and all(
        ".palette." in k for k in delta.missing_keys
    )
    pairs, reference = torch.load(ROOT / "colors.pt", weights_only=True)
    for k, m in enumerate([net.brain.adapt, net.act.adapt]):
        with torch.no_grad():
            code = m.white(reference[:, k] / 255)
            x, y = (pairs[:, k].float() / 255).unbind(2)
        opt = torch.optim.AdamW(m.palette.parameters(), lr=0.005)

        def error(m=m, x=x, y=y, k=k, code=code):
            with torch.no_grad():
                a = m.palette(x[352:], code[352:])
                print(
                    k,
                    "RGB validation MAE",
                    float((a - y[352:]).abs().mean() * 255),
                    flush=True,
                )

        error()
        for step in range(1800):
            i = torch.randint(352, (24, 1))
            j = torch.randint(2048, (24, 128))
            pred = m.palette(x[i, j], code[i[:, 0]])
            loss = F.smooth_l1_loss(pred, y[i, j], beta=0.01)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (799, 1399):
                opt.param_groups[0]["lr"] *= 0.35
            if (step + 1) % 600 == 0:
                error()
        torch.save(m.palette.state_dict(), C / f"palette{k}.pt")
    torch.save(net.state_dict(), C / "a03.pt")


if __name__ == "__main__":
    if "collect" in sys.argv:
        collect()
    else:
        train()
