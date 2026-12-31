"""Recognize held orientation and gripper offset from two collections of artwork."""

from copy import deepcopy

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import load
from expert.expert import set_state
from library_scene import ROOT, LibrarySim
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from training.closed_mount import RandomMount
from training.kit_data import BASE, OUT, frame, prepare


@torch.inference_mode()
def collect(act, test, *, dogs=False):
    seed = (174596 if test else 958302) + 10_000_000 * int(dogs)
    poses = np.load("data/D048.npz" if test else "data/D040.npz")
    z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    axes = np.stack(
        [FACE_RIGHT, np.cross(FACE_NORMALS, FACE_RIGHT), FACE_NORMALS], axis=-1
    )
    rotations = [np.linalg.matrix_power(z, i) @ b.T for b in axes for i in range(4)]
    if dogs:
        from trio_scene import TrioSim

        s = TrioSim()
    else:
        s = LibrarySim()
    rig = RandomMount(s)
    s.reset("scatter_0")
    home = s.data.qpos.copy()
    inputs, shift, labels = [], [], []
    hooks = [
        m.register_forward_pre_hook(lambda module, x, lst=lst: lst.append(x[0].clone()))
        for m, lst in ((act.contact.read, inputs), (act.contact.shift, shift))
    ]
    try:
        for i, (meta, state) in enumerate(
            zip(poses["meta"], poses["states"], strict=True)
        ):
            rng = np.random.default_rng([seed, i])
            c = int(meta[0] % 4)
            set_state(s, state)
            body = s.data.body(CUBES[c])
            pos = body.xpos.copy()
            tip = s.data.site("gripperframe")
            grasp = tip.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
            rel = np.rint(grasp.T @ body.xmat.reshape(3, 3))
            base = body.xmat.reshape(3, 3) @ rel.T
            offset = 1000 * (pos - tip.xpos) @ grasp[:, 1]
            for j, k in enumerate(rng.permutation(24)):
                if j % 6 == 0:
                    idx = i * 4 + j // 6
                    s.data.qpos[:] = home
                    rig.vary(seed, idx, shifted=True, train=not test)
                    obs = frame(s, "wrist")
                    grid, color, _ = act.adapt.grid(obs, act.adapt.initial())
                    set_state(s, state)
                ids = rng.permutation(4) + rng.integers(2, size=4) * 4
                ids[c] = rng.integers(4) + (8 if dogs else 4 * int((i + j) % 4 != 0))
                s.bind(ids)
                p = s.data.joint(CUBES[c] + "_free").qpos
                d = rng.uniform(-1.35, 1.35)
                p[:3] = pos + base[:, 1] * d * 0.001
                mujoco.mju_mat2Quat(p[3:], (base @ rotations[k]).ravel())
                mujoco.mj_forward(s.model, s.data)
                obs = frame(s, "wrist")
                rgb = act.adapt.sample(obs, grid[:, ::2, ::2], color)
                act.contact.vision(rgb)
                labels.append((k, offset + d * (base[:, 1] @ grasp[:, 1]), ids[c]))
            if (i + 1) % 14 == 0:
                print(seed, len(labels), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        s.close()
    return (
        torch.cat(inputs),
        torch.cat(shift),
        torch.tensor(labels, dtype=torch.float32),
    )


def train():
    prepare()
    torch.manual_seed(49372)
    act = load(BASE).act
    for test in (False, True):
        path = ROOT / f"held-{int(test)}.pt"
        if not path.exists():
            torch.save(collect(act, test), path)
    x, q, y = torch.load(ROOT / "held-0.pt", weights_only=True)
    a, b, t = torch.load(ROOT / "held-1.pt", weights_only=True)
    m = act.contact
    opt = torch.optim.AdamW([*m.read.parameters(), *m.shift.parameters()], lr=0.0015)
    best = (-1, -10)
    last = 0

    @torch.no_grad()
    def check(i):
        hit = m.read(a).argmax(1) == t[:, 0]
        errors = (m.shift(b)[:, 0] - t[:, 1]).abs()
        valid = [
            round(float(hit[t[:, 2].long() // 4 == k].float().mean()), 4)
            for k in range(2)
        ]
        print(
            i,
            "correct",
            int(hit.sum()),
            "of",
            len(t),
            "per set",
            valid,
            "offset median p95",
            errors.quantile(torch.tensor([0.5, 0.95])).tolist(),
            flush=True,
        )
        return min(valid), -float(errors.median())

    check(0)
    for it in range(1, 901):
        idx = torch.randint(len(x), (64,))
        loss = F.cross_entropy(
            m.read(x[idx] + 0.02 * torch.randn_like(x[idx])), y[idx, 0].long()
        )
        loss = loss + F.smooth_l1_loss(m.shift(q[idx])[:, 0], y[idx, 1])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            metric = check(it)
            if metric > best:
                torch.save(deepcopy(m.state_dict()), OUT / "held.pt")
                best = metric
                last = it
            if (best[0] >= 0.98 and best[1] > -0.6) or it - last >= 250:
                break


if __name__ == "__main__":
    train()
