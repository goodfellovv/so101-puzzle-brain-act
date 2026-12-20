"""Appearance curriculum for the already learned in-hand shift head."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.adapted import load
from expert.expert import set_state
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import CUBES
from training.float_data import BASE, DATA, OUT
from training.neural_probe import image
from training.rollin import diagnostics
from training.train_brain import ALL


@torch.no_grad()
def collect(net, extended=False, fine_test=False):
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    obs = []
    try:
        sets = [(0, 120)] if extended else [(0, 40), (8, 16)]
        if fine_test:
            sets = [(8, 16)]
        for i, k in sets:
            rng = np.random.default_rng(508173 if extended else 885415 + i)
            poses = np.load(f"data/D04{i}.npz")
            layout(s, 566938 if extended else 762139, i, "вишня")
            home = s.data.qpos.copy()
            enc, y = [], []
            extra = []
            for idx, ((key, g, h), state) in enumerate(
                zip(poses["meta"], poses["states"], strict=True)
            ):
                c = key % 4
                set_state(s, state)
                d, _, rot, _ = diagnostics(s, c)
                cube = s.data.body(CUBES[c])
                base = cube.xmat.reshape(3, 3).copy() @ rot.T
                pos = cube.xpos.copy()
                for j, code in enumerate(rng.integers(24, size=k)):
                    if j % (4 if extended else 5) == 0:
                        if extended and j % 24 == 0:
                            layout(s, 566938, idx * k + j, "вишня")
                            home = s.data.qpos.copy()
                        s.data.qpos[:] = home
                        rig.apply(
                            sample(
                                4513651 if extended else 951231 + i,
                                idx * k + j,
                                "both" if j or i or extended else "clean",
                            )
                        )
                        ref = net.adapt.encode(image(s.frames(["wrist"])["wrist"]))
                        set_state(s, state)
                    joint = s.data.joint(CUBES[c] + "_free")
                    delta = rng.uniform(-2.8, 2.8)
                    if extended and j % 2 == 0:
                        delta *= 0.45
                    joint.qpos[:3] = pos + base[:, 1] * delta / 1000
                    mujoco.mju_mat2Quat(joint.qpos[3:], (base @ ALL[code]).ravel())
                    mujoco.mj_forward(s.model, s.data)
                    raw = image(s.frames(["wrist"])["wrist"])
                    x = net.adapt.correct(raw, ref)[:, :, ::2, ::2]
                    contact = F.avg_pool2d(
                        x[:, :, 0:96, 40:120].mean(1, keepdim=True), 4
                    )
                    if extended or fine_test:
                        gray = x[:, :, 0:96, 40:120].mean(1, keepdim=True)
                        extra.append(
                            (F.avg_pool2d(gray, 2) * 255).round().byte().flatten()
                        )
                    enc.append((contact - 0.4).flatten())
                    y.append(d[1] + delta)
                if idx % 8 == 7:
                    print("set", i, "n", len(y), flush=True)
            obs.append((torch.stack(enc), torch.tensor(y, dtype=torch.float32)))
    finally:
        s.close()
    if extended or fine_test:
        torch.save(
            (*obs[0], torch.stack(extra)),
            DATA / ("hand_test.pt" if fine_test else "hand_aug.pt"),
        )
    else:
        torch.save(obs, DATA / "inhand.pt")


def run():
    torch.set_num_threads(1)
    torch.manual_seed(86127)
    torch.backends.nnpack.set_flags(False)
    act = load(BASE).act
    if not (DATA / "inhand.pt").exists():
        collect(act)
    (x, y), (a, b) = torch.load(DATA / "inhand.pt", weights_only=True)
    m = act.contact.shift

    @torch.no_grad()
    def metrics():
        return np.percentile(abs(m(a).flatten() - b).numpy(), [50, 95, 100])

    start = metrics()
    print("original", start, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0014)
    best = start[1]
    for i in range(1800):
        ids = torch.randint(len(y), (128,))
        loss = F.smooth_l1_loss(m(x[ids]).flatten(), y[ids], beta=0.18)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i in (499, 1099):
            opt.param_groups[0]["lr"] *= 0.35
        if (i + 1) % 200 == 0:
            med, q95, maximum = metrics()
            print(i + 1, med, q95, maximum, flush=True)
            if q95 < best:
                torch.save(m.state_dict(), OUT / "shift.pt")
                best = q95
            if med < 0.25 and q95 < min(0.75, start[1] * 0.75):
                break


if __name__ == "__main__":
    run()
