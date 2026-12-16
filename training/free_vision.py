"""Train a surface classifier on randomized cube images. Evaluate orientation separately."""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.free_vision import color, detect, segmenter
from brain_act.vision import axes
from training.free_views import OUT


def samples():
    rng = np.random.default_rng(62301)
    scale, bias = np.load("checkpoints/T10.npz")["projection"]
    pts = []
    cls = []
    for i in range(80):
        f = np.load(
            OUT / f"top{i:03d}.npz" if i < 48 else f"data/hierarchy/top{i - 48:03d}.npz"
        )
        frame = f["rgb"]
        mask = np.zeros(frame.shape[:2], "uint8")
        for row in f["labels"]:
            p = row[:2] * scale + bias
            corners = (
                p
                + np.array([[-30, -30], [30, -30], [30, 30], [-30, 30]])
                @ axes(row[-1])[:2]
            )
            cv2.fillConvexPoly(mask, np.rint(corners).astype("i"), 1)
        for label in (0, 1):
            ids = rng.choice(np.flatnonzero(mask.flatten() == label), 1200)
            pts.extend(frame.reshape(-1, 3)[ids])
            cls.extend([label] * len(ids))
    return color(np.stack(pts)), torch.tensor(cls)


@torch.inference_mode()
def check(net, eyes):
    scale, bias = np.load("checkpoints/T10.npz")["projection"]
    errors = []
    valid = 0
    for i in range(48, 68):
        f = np.load(OUT / f"top{i:03d}.npz")
        poses, ids = detect(net, eyes, f["rgb"])
        found = set()
        for (p, a), v in zip(poses, ids.tolist(), strict=True):
            c = v // 24
            x, y, face, yaw = f["labels"][c]
            err = np.linalg.norm((p - bias) / scale - [x, y]) * 1000
            deg = abs(np.rad2deg((a - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4))
            if err <= 1 and deg <= 2 and v % 24 // 4 == int(face):
                found.add(c)
            errors.append((err, deg))
        valid += len(found)
        if len(found) != 4 or len(poses) != 4:
            print("scene", i, "missing", set(range(4)) - found, "ids", ids.tolist())
    print(
        "VLA3",
        valid,
        "/80 candidates",
        len(errors),
        "mm/deg median p95 max",
        np.percentile(errors, [50, 95, 100], axis=0) if errors else "-",
    )
    return valid


if __name__ == "__main__":
    from brain_act.vla import load

    torch.manual_seed(92314)
    x, y = samples()
    model = segmenter()
    opt = torch.optim.AdamW(model.parameters(), lr=0.025)
    eyes = load("checkpoints/VLA2.pt").eyes
    for i in range(250):
        ids = torch.randint(0, len(x), (2048,))
        pred = model(x[ids])
        opt.zero_grad()
        F.cross_entropy(pred, y[ids]).backward()
        opt.step()
        if (i + 1) % 50 == 0:
            print("step", i + 1)
            check(model, eyes)
    torch.save(model.state_dict(), "checkpoints/F04.pt")
