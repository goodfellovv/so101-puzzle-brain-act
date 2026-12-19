"""Refine the in-hand feature with jittered grasp supervision. No acceptance inputs."""

from copy import deepcopy

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import load
from expert.expert import set_state
from pixel_render import PixelSim
from sim import CUBES
from training.neural_readout import C
from training.rollin import diagnostics
from training.train_brain import ALL


def encode(rgb):
    x = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255
    return (F.avg_pool2d(x[:, :, :96, 40:120].mean(1, keepdim=True), 4) - 0.4).flatten()


def extra(s):
    rng = np.random.default_rng(625540)
    xc = []
    yc = []
    for i, limit in [(0, 56), (8, 28)]:
        f = np.load(f"data/D04{i}.npz")
        for (m, _, _), state in zip(f["meta"][:limit], f["states"][:limit]):
            c = m % 4
            set_state(s, state)
            d, _, rot, _ = diagnostics(s, c)
            mat = s.data.body(CUBES[c]).xmat.copy().reshape(3, 3) @ rot.T
            j = s.data.joint(CUBES[c] + "_free")
            xyz = j.qpos[:3].copy()
            for code in rng.integers(24, size=36):
                shift = rng.uniform(-2.8, 2.8)
                j.qpos[:3] = xyz + mat[:, 1] * shift / 1000
                mujoco.mju_mat2Quat(j.qpos[3:], (mat @ ALL[code]).ravel())
                mujoco.mj_forward(s.model, s.data)
                xc.append(encode(s.frames(["wrist"])["wrist"][::2, ::2].copy()))
                yc.append(d[1] + shift)
        print("extra", len(yc), flush=True)
    return torch.stack(xc), torch.tensor(yc, dtype=torch.float32)


def recorded(s):
    x = []
    y = []
    for i in [0, 1]:
        with np.load(f"outputs/neural/dev-n17/dev{i}.npz") as z:
            code = z["latent"][:, 0].astype(int)
            targets = z["goal"]
            q = z["qpos"]
        for k in np.flatnonzero((code > 3) & (code < 58) & (code != np.roll(code, 1))):
            s.data.qpos[:] = q[k]
            mujoco.mj_forward(s.model, s.data)
            d, _, _, held = diagnostics(s, int(targets[k, 0]))
            if held:
                x.append(encode(s.frames(["wrist"])["wrist"][::2, ::2].copy()))
                y.append(d[1])
    return torch.stack(x), torch.tensor(y)


@torch.no_grad()
def metrics(m, splits):
    errors = [(m(x).flatten() - y).abs() for x, y in splits]
    stats = [np.percentile(e.numpy(), [50, 95, 100]) for e in errors]
    print(
        "validation / development",
        [(len(e), q.round(4).tolist()) for e, q in zip(errors, stats)],
        flush=True,
    )
    return np.stack(stats)


def run():
    torch.manual_seed(85842)
    net = load(C + "n17.pt")
    z = np.load("data/pixel/hand.npz")
    frame = torch.stack([encode(t) for t in z["rgb"]])
    label = torch.tensor(z["label"][:, 1], dtype=torch.float32)
    s = PixelSim()
    try:
        dev = recorded(s)
        val = [(frame[840:], label[840:]), dev]
        base = metrics(net.act.contact.shift, val)
        xc, yc = extra(s)
    finally:
        s.close()
    x = torch.cat([frame[:840], xc])
    y = torch.cat([label[:840], yc])
    m = deepcopy(net.act.contact.shift)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0017)
    for it in range(1800):
        ix = torch.randint(len(y), (128,))
        loss = F.smooth_l1_loss(m(x[ix]).flatten(), y[ix], beta=0.24)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (549, 1149):
            opt.param_groups[0]["lr"] *= 0.45
        if it % 200 == 199:
            print(it + 1, flush=True)
            out = metrics(m, val)
            if (
                out[0, 0] < 0.25
                and out[0, 1] < 0.85 * base[0, 1]
                and out[1, 0] <= base[1, 0]
            ):
                net.act.contact.shift = m
                torch.save(net.state_dict(), C + "aligned.pt")
                return
    print("not selected")


if __name__ == "__main__":
    run()
