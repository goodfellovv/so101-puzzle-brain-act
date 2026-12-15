"""Labeled training RGB and dev probes. Store only RGB as input to the detector."""

from pathlib import Path

import numpy as np

from evaluate import schedule
from sim import CUBES, Sim
from task import face_yaw, layout, prepare_cube, top_face


def cache():
    cache = Path("data/top")
    cache.mkdir(exist_ok=True, parents=True)
    s = Sim()
    dev, fruits = schedule(True)
    for i in range(16):
        path = cache / f"{i}.npz"
        if path.exists():
            continue
        if i < 6:
            key = layout(s, 82000, i, "банан")
            for cube in CUBES:
                assert prepare_cube(s, s.data.body(cube), i, 0.0)
        else:
            key = layout(s, dev, i - 6, fruits[i - 6])
        labels = []
        for n in CUBES:
            cube = s.data.body(n)
            f = top_face(cube)
            yaw = face_yaw(cube, f)
            labels.append(
                np.r_[
                    cube.xpos[:2],
                    f,
                    round(yaw * 2 / np.pi) % 4,
                    yaw - round(yaw * 2 / np.pi) * np.pi / 2,
                ]
            )
        rgb = s.frames(["top"])["top"]
        np.savez(path, rgb=rgb, labels=labels, cluster=int(key[-1]))
        print(i, key)
    s.close()


def train():
    from brain_act.vision import observe, patch

    centers = np.load("checkpoints/M02.npz")["centers"]
    # Static pinhole calibration is distilled into a 2-D affine pixel transform.
    s = Sim(render=False)
    s.reset("scatter_0")
    camera = s.model.cam("top")
    scale = (
        np.array([1.0, -1.0])
        * 240
        / np.tan(np.deg2rad(camera.fovy[0] / 2))
        / (camera.pos[2] - 0.03994)
    )
    bias = np.array([319.5, 239.5]) - scale * camera.pos[:2]
    appearance = np.empty((4, 6, 4, 30, 30, 3), dtype="f")
    for f in range(6):
        src = np.load(f"data/top/{f}.npz")
        for c, label in enumerate(src["labels"]):
            crop = patch(src["rgb"], label[:2] * scale + bias, 0.0)
            for q in range(4):
                appearance[c, f, q] = np.rot90(crop, q)
    s.close()
    w = {
        "centers": centers,
        "projection": np.stack([scale, bias]),
        "appearance": appearance,
        "radius": scale[0] * 0.02,
    }
    np.savez("checkpoints/V05.npz", **w)
    rows = []
    for i in range(6, 16):
        src = np.load(f"data/top/{i}.npz")
        pred = observe(src["rgb"], w)
        for j, (k, p, a, c, f, q) in enumerate(pred):
            l = src["labels"][j]
            correct = (
                k // 4 == int(src["cluster"]) and j == c and l[2] == f and l[3] == q
            )
            er = np.linalg.norm(p - l[:2]) * 1000
            yaw = abs(np.rad2deg(a - l[4]))
            rows.append([correct, er, yaw])
            print(i - 6, j, bool(correct), round(er, 3), round(yaw, 3), k, c, f, q)
    print(
        "correct",
        sum(int(r[0]) for r in rows),
        "errors",
        np.percentile(rows, [50, 95, 100], axis=0),
    )


if __name__ == "__main__":
    cache()
    train()
