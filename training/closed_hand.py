"""Measure the learned in-hand observation model under different mounts and lights."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from expert.expert import set_state
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from training.closed_mount import RandomMount


def render(folder, seed, part=8, repeats=1):
    # Training labels are used only here and never consumed by the robot.
    z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    bases = np.stack(
        [FACE_RIGHT, np.cross(FACE_NORMALS, FACE_RIGHT), FACE_NORMALS], axis=-1
    )
    rotations = [np.linalg.matrix_power(z, i) @ b.T for b in bases for i in range(4)]
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    poses = np.load(f"data/D04{part}.npz")
    folder.mkdir(exist_ok=True, parents=True)
    layout(s, seed, 0, "яблоко")
    home = s.data.qpos.copy()
    rows = []
    try:
        for i, ((key, g, h), state) in enumerate(
            zip(poses["meta"], poses["states"], strict=True)
        ):
            rng = np.random.default_rng([seed, i])
            c = key % 4
            set_state(s, state)
            body = s.data.body(CUBES[c])
            pos = body.xpos.copy()
            site = s.data.site("gripperframe")
            grasp = site.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
            rel = np.rint(grasp.T @ body.xmat.reshape(3, 3))
            base = body.xmat.reshape(3, 3) @ rel.T
            offset = 1000 * (pos - site.xpos) @ grasp[:, 1]
            for j, k in enumerate(
                np.concatenate([rng.permutation(24) for _ in range(repeats)])
            ):
                if j % 6 == 0:
                    idx = len(rows) // 6
                    s.data.qpos[:] = home
                    rig.vary(seed, idx, shifted=idx % 2 == 0, train=part == 0)
                    ref = s.frames(["wrist"])["wrist"]
                    set_state(s, state)
                    views = [ref]
                joint = s.data.joint(CUBES[c] + "_free")
                delta = rng.uniform(-1.35, 1.35)
                joint.qpos[:3] = pos + base[:, 1] * delta * 0.001
                mujoco.mju_mat2Quat(joint.qpos[3:], (base @ rotations[k]).ravel())
                mujoco.mj_forward(s.model, s.data)
                views.append(s.frames(["wrist"])["wrist"])
                rows.append(
                    [k, offset + delta * (base[:, 1] @ grasp[:, 1]), idx % 2, c, g, h]
                )
                if len(views) == 7:
                    np.save(folder / f"{idx:04}.npy", np.stack(views))
            if (i + 1) % 14 == 0:
                print("states", i + 1, "images", len(rows), flush=True)
        np.save(folder / "labels.npy", np.array(rows))
    finally:
        s.close()


def measure(folder):
    import torch

    from brain_act.floating import load
    from training.closed_data import OUT, prepare

    prepare()
    net = load(OUT / "compare.pt").act
    labels = np.load(folder / "labels.npy")
    values = []
    features = []
    with torch.inference_mode():
        hook = net.contact.read.register_forward_pre_hook(
            lambda m, x: features.append(x[0].numpy())
        )
        for i in range(len(labels) // 6):
            frames = (
                torch.from_numpy(np.load(folder / f"{i:04}.npy"))
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            grid, color, _ = net.adapt.grid(frames[:1], net.adapt.initial())
            x = net.adapt.sample(
                frames[1:], grid[:, ::2, ::2].expand(6, -1, -1, -1), color.expand(6, -1)
            )
            pred, shift = net.contact.vision(x)
            values.append(np.stack([pred.argmax(1).numpy(), shift[:, 0].numpy()], 1))
        hook.remove()
    values = np.vstack(values)
    np.savez(
        folder / "features.npz", rgb=np.vstack(features), labels=labels, estimate=values
    )
    for k in [0, 1, -1]:
        subset = (labels[:, 2] == k) | (k == -1)
        n = int(subset.sum())
        mistakes = labels[subset, 0] != values[subset, 0]
        errors = abs(labels[subset, 1] - values[subset, 1])
        print(
            ["shifted", "standard", "combined"][k],
            n,
            "errors",
            int(mistakes.sum()),
            "mm p50/p95",
            np.percentile(errors, [50, 95]).round(3),
        )
        print(
            "confusions",
            np.stack([labels[subset, 0], values[subset, 0]], 1)[mistakes]
            .astype(int)
            .tolist()[:20],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["render", "measure"])
    p.add_argument("--seed", type=int, default=923147)
    p.add_argument("--part", type=int, default=8)
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    folder = Path("outputs/closed") / f"hand-{args.seed}"
    if args.mode == "render":
        render(folder, args.seed, args.part, args.repeats)
    else:
        measure(folder)
