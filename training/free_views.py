"""Generate supervised views in independent train and development splits."""

from pathlib import Path

import numpy as np

from free_layout import layout
from sim import CUBES, Sim
from task import face_yaw, top_face

OUT = Path("data/vla3")


def collect():
    s = Sim(light_render=True)
    try:
        for i in range(68):
            layout(s, 92312 if i < 48 else 92313, i if i < 48 else i - 48, "груша")
            labels = []
            for name in CUBES:
                body = s.data.body(name)
                f = top_face(body)
                labels.append([*body.xpos[:2], f, face_yaw(body, f)])
            np.savez_compressed(
                OUT / f"top{i:03d}.npz", rgb=s.frames(["top"])["top"], labels=labels
            )
            if i % 10 == 0:
                print("view", i)
    finally:
        s.close()


def baseline():
    import torch

    from brain_act.vla import load

    model = load("checkpoints/VLA2.pt")
    correct = 0
    with torch.inference_mode():
        for i in range(48, 68):
            f = np.load(OUT / f"top{i:03d}.npz")
            g, goals, ids = model.eyes.locate(f["rgb"])
            for j, t in enumerate(goals):
                pix = (
                    model.eyes.anchors[4 * g + j].numpy()
                    + t[:2] * 0.0085 * model.eyes.scale.numpy()
                )
                scale, bias = np.load("checkpoints/T10.npz")["projection"]
                p = (pix - bias) / scale
                correct += int(
                    np.linalg.norm(p - f["labels"][int(ids[j]) // 24, :2]) < 0.001
                )
    print("VLA2 located", correct, "/80")


if __name__ == "__main__":
    collect()
    baseline()
