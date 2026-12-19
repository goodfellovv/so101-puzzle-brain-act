"""Fit the image-to-joint embedding. All coordinates, geometry and SVD are training-only."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Readout, SceneTokens
from training.pixel_data import ROOT

FILES = ("vla3/raised0", "vla3/pick2", "transfer/lift")
C = "checkpoints/neural/"


def axes():
    values = []
    for file in FILES:
        z = np.load(f"data/{file}.npz")
        x = z["x"].reshape(25, 23, -1)
        a = z["y"].reshape(25, 23, -1)[:, 11]
        u, _s, _v = np.linalg.svd(a - a.mean(0), full_matrices=False)
        r = u[:, 0] * np.sign(u[-1, 0])
        values.append([x[:, 11, 0], (r - r.mean()) / r.std() * 0.52])
    return np.array(values)


@torch.no_grad()
def train(m):
    # The same training fields are shared across the full sensor lattice.
    rng = np.random.default_rng(35846)
    n = 380
    xy = rng.uniform(-3.6, 3.6, (n, 2))
    t = rng.uniform(-np.pi, np.pi, n)
    length = rng.uniform(0.65, 1.3, n)
    inp = np.c_[xy / 4, length * np.cos(t), length * np.sin(t)]
    enc = m.encode(torch.tensor(inp).float()).double().numpy()
    mat = np.c_[np.ones(n), inp, enc]
    inv = np.linalg.pinv(mat, rcond=2.0e-6)
    pts = (
        np.stack(np.meshgrid(np.arange(34), np.arange(34)), -1).reshape(-1, 2) * 4
        + 13.5
    )
    x, y = ((pts[:, None] + xy) * 0.002 + [0.02 - 0.0388353, -0.16]).transpose(2, 0, 1)
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    rr = np.clip(r, 0.085, 0.29)
    scores = np.stack([(0.145 - rr) * 100, np.zeros_like(rr), (rr - 0.229) * 100], -1)
    codes = np.stack([np.interp(rr, a, b) for a, b in axes()], -1)
    targets = np.concatenate(
        [
            scores,
            codes,
            phi[:, :, None],
            np.stack([length * np.cos(t - 4 * phi), length * np.sin(t - 4 * phi)], -1),
        ],
        -1,
    )
    W = inv @ targets
    m.keys.weight.copy_(torch.from_numpy(W.reshape(len(W), -1)))
    # Learn a codebook for the final feature using labelled motion categories.
    b = (torch.arange(160) + 0.5) / 160 * 2 - 1
    ex = (torch.arange(6400) + 0.5) / 6400 * 2 - 1
    x = torch.stack([(ex * torch.pi).cos(), (ex * torch.pi).sin()], 1)
    label = F.one_hot(torch.arange(len(x)) // 40, 160).float()
    weights = label.T @ x / 40
    m.bank[0].weight.copy_(weights * 6600)
    m.bank[0].bias.zero_()
    m.bank[2].weight.copy_(b[None])
    m.bank[2].bias.zero_()


@torch.no_grad()
def check(m):
    vision = SceneTokens()
    vision.load_state_dict(torch.load(C + "tokens.pt", weights_only=True))
    raw = np.load(ROOT / "wrist.npy", mmap_mode="c")[-64:]
    labels = np.load(ROOT / "labels.npy")[-64:]
    z = []
    for i in range(0, len(raw), 8):
        batch = torch.from_numpy(raw[i : i + 8]).permute(0, 1, 4, 2, 3).float() / 255
        enc = vision(batch)
        cols = []
        for goal in torch.eye(4):
            k, f, _ = m(*enc[:3], goal.expand(len(batch), -1))
            cols.append(torch.cat([k.argmax(1, keepdim=True), f], 1).numpy())
        z.extend(np.stack(cols, 1))
    z = np.array(z)
    axis = axes()
    lengths = np.stack([np.interp(z[:, :, 1], v, u) for u, v in axis], -1)
    r = np.take_along_axis(lengths, z[:, :, :1].astype(int), axis=2)[:, :, 0]
    xyz = labels[:, :, :2] * 0.002 + [0.02 - 0.0388353, -0.16]
    p = r[:, :, None] * np.stack([np.cos(z[:, :, 2]), np.sin(z[:, :, 2])], -1)
    err = np.linalg.norm(p - xyz, axis=2) * 1000
    ang = np.degrees(z[:, :, 3] * np.pi / 4 + z[:, :, 2] - labels[:, :, 3])
    ori = abs((ang + 45) % 90 - 45)
    print(
        "equivalent errors",
        np.percentile(err, [50, 90, 95, 99]),
        np.percentile(ori, [50, 90, 95, 99]),
    )
    print("both", int(((err < 3) & (ori < 10)).sum()), "of", err.size)
    torch.save(m.state_dict(), C + "readout.pt")


if __name__ == "__main__":
    torch.manual_seed(164394)
    m = Readout()
    train(m)
    check(m)
