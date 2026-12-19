"""Generate scene-independent views of fingers, with and without objects."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Wrist
from pixel_render import PixelSim
from training.pixel_data import ROOT, VIEWS


def collect(net, n=1536):
    env = PixelSim()
    rng = np.random.default_rng(954712)
    images = []
    try:
        for i in range(n):
            if i % 20 == 0:
                env.reset("scatter_" + str((i // 20) % 4))
            q = rng.uniform(*env.model.actuator_ctrlrange.T)
            if i % 4 == 0:
                q[:5] = VIEWS[i // 4 % 2, :5] + rng.normal(0, 0.08, 5)
            if i % 4 == 1:
                q[:5] = [0.1, -0.3, 0.3, 1.56, 0] + rng.normal(0, 0.1, 5)
            k = i // 7 % 3
            q[5] = rng.uniform(*[(-0.174, 0.11), (0.233, 0.35), (0.433, 0.65)][k])
            env.data.qpos[:6] = q
            mujoco.mj_forward(env.model, env.data)
            rgb = env.frames(["wrist"])["wrist"][::2, ::2].copy()
            x = torch.tensor(rgb).permute(2, 0, 1)[None].float() / 255
            images.append((net.encode(x)[0], k))
            if i % 384 == 383:
                print("render", i + 1, flush=True)
    finally:
        env.close()
    z, y = zip(*images)
    torch.save((torch.stack(z), torch.tensor(y)), "data/neural/fingers.pt")


def train(m):
    frame, label = torch.load("data/neural/fingers.pt", weights_only=True)
    z = np.load(ROOT / "hand.npz")
    hands = m.encode(torch.tensor(z["rgb"]).permute(0, 3, 1, 2).float() / 255)
    x = torch.cat([frame[:-256], hands[:840]])
    y = torch.cat([label[:-256], torch.ones(840, dtype=torch.long)])
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    best = 0
    for i in range(500):
        j = torch.randint(len(y), (96,))
        loss = F.cross_entropy(m.net(x[j]), y[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 49:
            with torch.no_grad():
                a = int((m.net(frame[-256:]).argmax(-1) == label[-256:]).sum())
                b = int((m.net(hands[840:]).argmax(-1) == 1).sum())
                print(i + 1, a, "/256", b, "/280", flush=True)
                if a + b > best:
                    best = a + b
                    torch.save(m.state_dict(), "checkpoints/neural/wrist.pt")
                if a >= 251 and b >= 279:
                    break


if __name__ == "__main__":
    torch.manual_seed(71587)
    m = Wrist()
    collect(m)
    train(m)
