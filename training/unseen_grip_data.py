"""Generate wrist-camera training crops on diverse synthetic printed materials."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from expert.expert import set_state
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare
from training.train_brain import ALL
from training.trio_sources import TrainingSim

DATA = Path("data/unseen")
MODELS = Path("checkpoints/unseen")
RANGES = {"train": (3447135, 20, 40), "dev": (1759382, 6, 48)}


@torch.inference_mode()
def collect():
    prepare()
    DATA.mkdir(parents=True, exist_ok=True)
    s = TrainingSim()
    rig = RandomMount(s)
    act = load(OUT / "k62.pt").act.core
    try:
        s.reset("scatter_0")
        home = s.data.qpos.copy()
        for split, (seed, groups, series) in RANGES.items():
            rng = np.random.default_rng(seed)
            with np.load(f"data/D{series:03}.npz") as poses:
                states, meta = poses["states"], poses["meta"]
            for g in range(groups):
                path = DATA / f"grip-{split}-{g:02}.pt"
                if path.exists():
                    raise FileExistsError(path)
                art = s.register(0, seed + g)
                views, labels = [], []
                for j in range(8):
                    idx = int(rng.integers(len(states)))
                    c = int(meta[idx, 0] % 4)
                    set_state(s, states[idx])
                    body = s.data.body(CUBES[c])
                    tip = s.data.site("gripperframe")
                    pos = body.xpos.copy()
                    hand = tip.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
                    rel = np.rint(hand.T @ body.xmat.reshape(3, 3))
                    basis = body.xmat.reshape(3, 3) @ rel.T
                    offset = 1000 * (pos - tip.xpos) @ hand[:, 1]
                    for r, code in enumerate(rng.permutation(24)):
                        if r % 4 == 0:
                            s.data.qpos[:] = home
                            rig.vary(
                                seed,
                                g * 48 + j * 6 + r // 4,
                                shifted=True,
                                train=split == "train",
                            )
                            obs = frame(s, "wrist")
                            grid, color, _ = act.adapt.grid(obs, act.adapt.initial())
                            set_state(s, states[idx])
                        ids = rng.permutation(4)
                        s.bind(ids)
                        joint = s.data.joint(CUBES[c] + "_free")
                        delta = rng.uniform(-3.75, 3.75)
                        if r % 3 == 0:
                            delta *= 0.35
                        joint.qpos[:3] = pos + basis[:, 1] * delta * 0.001
                        mujoco.mju_mat2Quat(joint.qpos[3:], (basis @ ALL[code]).ravel())
                        mujoco.mj_forward(s.model, s.data)
                        raw = frame(s, "wrist")
                        rgb = act.adapt.sample(raw, grid[:, ::2, ::2], color)
                        label = offset + delta * (basis[:, 1] @ hand[:, 1])
                        labels.append([ids[c], code, label])
                        views.append((rgb[0, :, :108, 32:144] * 255).round().byte())
                torch.save(
                    (
                        art,
                        torch.stack(views),
                        torch.tensor(labels, dtype=torch.float32),
                    ),
                    path,
                )
                print(split, g + 1, len(labels), flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    collect()
