"""Off-policy wrist corrections on local displacements of the training target."""

import mujoco
import numpy as np
import torch

from brain_act.pixel import PixelACT, Target, tensor
from pixel_layout import sample, set_cubes
from pixel_render import PixelSim
from training.pixel_motor import examples


def data(m, n=1200):
    s = PixelSim()
    rng = np.random.default_rng(591117)
    rows = []
    try:
        for code, x, y in examples(m, s):
            # Two matched views at fixed proprioception, opposite translational errors.
            if code in [1, 2, 3]:
                for _ in range(n // 6):
                    i = rng.integers(len(y))
                    r = x[i, 0] * float(m.norm[code - 1, 1]) + float(
                        m.norm[code - 1, 0]
                    )
                    theta = x[i, 1]
                    k = rng.integers(21, 54)
                    cube = rng.integers(4)
                    goal = Target(int(cube), int(rng.integers(6)), 0, int(cube))
                    pos, f, a = sample(105493, len(rows))
                    a[cube] = theta + x[i, 2] + rng.integers(4) * np.pi / 2
                    s.reset("scatter_0")
                    q = y[i, k - 2].copy()
                    s.data.qpos[:6] = q
                    for sign in (-1, 1):
                        dt = sign * 0.002 / r
                        pos[cube] = [0.0388353, 0] + r * np.array(
                            [np.cos(theta + dt), np.sin(theta + dt)]
                        )
                        set_cubes(s, pos, f, a)
                        frame = s.frames(["wrist"])["wrist"]
                        u = y[i, k]
                        correction = np.array([-dt, 0, 0, 0, -dt, 0]) * 0.25
                        rows.append(
                            (
                                tensor(frame)[0, :, ::20, ::20].contiguous(),
                                q,
                                goal.vector(),
                                u,
                                correction,
                            )
                        )
            else:
                for _ in range(12 if code else 150):
                    i, k = rng.integers(len(y)), rng.integers(y.shape[1])
                    s.reset("scatter_0")
                    q = y[i, max(k - 2, 0)].copy()
                    s.data.qpos[:6] = q
                    mujoco.mj_forward(s.model, s.data)
                    frame = s.frames(["wrist"])["wrist"]
                    c = int(rng.integers(4))
                    goal = Target(c, int(rng.integers(6)), 0, c)
                    rows.append(
                        (
                            tensor(frame)[0, :, ::20, ::20].contiguous(),
                            q,
                            goal.vector(),
                            y[i, k],
                            np.zeros(6),
                        )
                    )
    finally:
        s.close()
    rgb, q, goals, u, dy = zip(*rows)
    return (
        torch.stack(rgb).contiguous(),
        torch.tensor(np.array(q)).float(),
        torch.stack(goals),
        torch.tensor(np.array(u)).float(),
        torch.tensor(np.array(dy)).float(),
    )


def train(m):
    frame, q, goal, u, dy = data(m)
    print("training", len(q), flush=True)
    opt = torch.optim.AdamW(m.servo.parameters(), lr=0.002)
    valid = torch.arange(150, 250)
    train = torch.cat((torch.arange(150), torch.arange(250, len(q))))
    for step in range(300):
        idx = train[torch.randint(len(train), (96,))]
        pred = m.servo.regress(frame[idx], q[idx], goal[idx], u[idx])
        loss = ((pred - dy[idx]) * 1000).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in [149, 249]:
            opt.param_groups[0]["lr"] *= 0.2
        if step % 100 == 99:
            with torch.no_grad():
                p = m.servo.regress(frame[valid], q[valid], goal[valid], u[valid])
                print(
                    "matched visual correction signs",
                    step,
                    int((p[:, 0] * dy[valid, 0] > 0).sum()),
                    "mean paired change",
                    float((p[::2] - p[1::2]).abs().mean()),
                )
    torch.save(m.state_dict(), "checkpoints/pixel-act.pt")


if __name__ == "__main__":
    torch.manual_seed(23492)
    m = PixelACT()
    m.load_state_dict(torch.load("checkpoints/pixel-base.pt", weights_only=True))
    train(m)
