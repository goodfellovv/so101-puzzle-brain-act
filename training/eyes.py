"""Supervised camera training with a separate fixed development split."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.scene_encoder import Eyes, patch

ROOT = Path("data/hierarchy")


def learn(net, x, y, steps=250):
    x = torch.stack(x)
    y = torch.tensor(y)
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for step in range(steps):
        opt.zero_grad()
        out = net(x)
        if step % 5 == 0 and torch.equal(y, out.argmax(1)) and step >= 30:
            print("classification", len(y), "success", step)
            return
        F.cross_entropy(out, y).backward()
        opt.step()
    raise ValueError("head failed to separate examples")


def train():
    from transformers import Dinov2Model

    torch.manual_seed(86124)
    w = dict(np.load("checkpoints/T10.npz"))
    eye = Eyes(
        Dinov2Model.from_pretrained("downloads/dino").eval().requires_grad_(False)
    ).eval()
    a, b = w["projection"]
    eye.scale.copy_(torch.tensor(a))
    eye.anchors.copy_(torch.tensor(w["centers"] * a + b))
    eye.targets.copy_(torch.tensor(w["cells"] * a + b))
    eye.priors.copy_(torch.tensor(w["priors"][16:]))
    eye.projection.copy_(torch.tensor(w["wrist_projection"]))
    gs, groups, cs, flags, crops, y = [], [], [], [], [], []
    for i in range(120):
        f = np.load(ROOT / f"top{i:03d}.npz")
        rgb = f["rgb"]
        cs.extend(eye.cells(rgb))
        flags.extend([int(f["flags"]) >> j & 1 for j in range(4)])
        if i >= 80:
            continue
        gs.append(eye.scene(rgb))
        groups.append(int(f["cluster"]))
        for c, (x1, x2, face, q, yaw) in enumerate(f["labels"]):
            crop = patch(rgb, np.array([x1, x2]) * a + b, yaw)
            for k in range(4):
                crops.append(np.rot90(crop, k))
                y.append(c * 24 + int(face) * 4 + (int(q) + k) % 4)
    learn(eye.cluster, gs, groups)
    learn(eye.occupied, cs, flags)
    for part in [0, 8]:
        x0, y0 = [], []
        for path in sorted(ROOT.glob(f"grip{part}-*.npz")):
            f = np.load(path)
            x0.append(eye.hand(f["rgb"], int(f["mode"]) + 1))
            y0.append(float(f["position"][1]))
        x0 = torch.stack(x0)
        y0 = torch.tensor(y0, dtype=torch.float64)
        if part == 0:
            with torch.no_grad():
                X = torch.cat([x0, torch.ones_like(x0[:, :1])], 1)
                coef = torch.linalg.solve(X.T @ X + torch.eye(7) * 0.03, X.T @ y0)
                eye.wrist.weight.copy_(coef[:-1][None])
                eye.wrist.bias.copy_(coef[-1:])
        print(
            "wrist part",
            part,
            "median p95 max",
            np.percentile(
                (eye.wrist(x0).flatten() - y0).abs().detach().numpy(), [50, 95, 100]
            ),
        )
    # Ridge classifier on frozen CLS and pooled patch tokens.
    with torch.no_grad():
        x = torch.cat([eye.visual(crops[i : i + 16]) for i in range(0, len(y), 16)])
        print("DINO features", x.shape)
        target = F.one_hot(torch.tensor(y), 96).float()
        beta = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1]) * 0.01, x.T @ target)
        eye.appearance.weight.copy_(beta.T)
        eye.appearance.bias.zero_()
        torch.save(eye.state_dict(), "checkpoints/H12.pt")
        eval_eyes(eye, w)


def eval_eyes(eye, w):
    err = []
    for i in range(6, 16):
        d = np.load(f"data/top/{i}.npz")
        group, goals, ids = eye.locate(d["rgb"])
        for j, (p, vis) in enumerate(zip(goals, ids)):
            x1, x2, f, q, a = d["labels"][j]
            correct = group == int(d["cluster"]) and j * 24 + 4 * int(f) + int(
                q
            ) == int(vis)
            xy = w["centers"][group * 4 + j] + p[:2] * 0.0085
            err.append(
                [
                    int(correct),
                    1000 * np.linalg.norm(xy - [x1, x2]),
                    abs(np.rad2deg(a - p[2] * 0.145)),
                ]
            )
            if not correct:
                print(
                    "error",
                    i,
                    j,
                    int(vis),
                    j * 24 + 4 * int(f) + int(q),
                    group,
                    int(d["cluster"]),
                )
    print(
        "dev /40",
        sum(x[0] for x in err),
        "median p95 max mm / degrees",
        np.percentile(np.array(err)[:, 1:], [50, 95, 100], axis=0),
    )


if __name__ == "__main__":
    train()
