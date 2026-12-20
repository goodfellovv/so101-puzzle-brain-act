"""Fit frozen-backbone spatial transformer heads to MuJoCo calibration data."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.adapted import FlexibleController
from robust_scene import rotation, sample
from training.robust_data import N55, ROOT, C


def initialize():
    model = FlexibleController()
    delta = model.load_state_dict(
        torch.load(N55, weights_only=True), strict=False, assign=True
    )
    assert not delta.unexpected_keys and all(".adapt." in k for k in delta.missing_keys)
    return model.eval()


def contrast(m):
    # Low-reflectance training colours under the specified light envelope.
    layer = m.contrast[0]
    opt = torch.optim.AdamW(layer.parameters(), lr=0.25, weight_decay=0)
    for _ in range(600):
        ref = torch.rand(256, 1)
        x = ref + torch.randn(256, 3) * 0.024
        z = F.linear(x, layer.weight.flatten(1), layer.bias)
        loss = F.binary_cross_entropy_with_logits(z, (ref < 0.205).float())
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(
        "contrast",
        layer.weight.detach().flatten().numpy(),
        layer.bias.item(),
        flush=True,
    )


def lattice(height, width):
    v, u = np.meshgrid(
        np.linspace(-119.5, 119.5, height),
        np.linspace(-159.5, 159.5, width),
        indexing="ij",
    )
    return np.stack([u / 160, v / 120], -1)


def labels(angles, k):
    focal = 120 / np.tan(np.deg2rad([15.0, 30.0][k]))
    uv = lattice(24, 32)
    rays = np.c_[uv.reshape(-1, 2) * [160 / focal, -120 / focal], -np.ones(24 * 32)]
    R = np.empty((len(angles), 3, 3))
    for j, d in enumerate(angles):
        mujoco.mju_quat2Mat(R[j].ravel(), rotation(d))
    new = rays @ R
    flow = new[:, :, :2] / -new[:, :, 2:] * [focal / 160, -focal / 120] - uv.reshape(
        1, -1, 2
    )
    return flow.transpose(0, 2, 1).reshape(len(angles), -1)


def linear(layer, h, y, alpha):
    h = h.double().numpy()
    y = np.asarray(y, dtype=np.float64)
    hm, ym = h.mean(0), y.mean(0)
    x = h - hm
    A = x.T @ x
    A.flat[:: len(A) + 1] += alpha
    W = np.linalg.solve(A, x.T @ (y - ym))
    layer.weight.copy_(torch.from_numpy(W.T))
    layer.bias.copy_(torch.from_numpy(ym - hm @ W))


def colors(n):
    v = []
    for i in range(n):
        spec = sample(
            698279, i, "clean" if i % 20 == 1 else "camera" if i % 20 == 3 else "both"
        )
        v.append(1.0 / (np.array(spec["tint"]) * spec["brightness"]))
    return np.array(v)


@torch.no_grad()
def train(m, k):
    views = np.load(ROOT / "start.npy", mmap_mode="r")
    y = np.load(ROOT / "rot.npy")[:, k]
    assert len(views) == len(y) == 4608
    n = 4096
    features, white = [], []
    for i in range(0, len(y), 32):
        rgb = (
            torch.from_numpy(views[i : i + 32, k].copy()).permute(0, 3, 1, 2).float()
            / 255
        )
        h, c = m.features(rgb)
        features.append(h)
        white.append(c)
    x, c = torch.cat(features), torch.cat(white)
    print(
        k,
        "features",
        x.shape,
        "color p1,p99",
        np.percentile(c.numpy(), [1, 99], axis=0),
        flush=True,
    )
    linear(m.white[2], m.white[:2](c[:n]), colors(n), 0.000002)
    m.base.copy_(torch.from_numpy(lattice(240, 320)))
    m.flow[0].weight.mul_(0.25)
    linear(
        m.flow[2], m.flow[:2](torch.from_numpy(y[:n]).float()), labels(y[:n], k), 1e-8
    )
    np.savez(ROOT / f"enc{k}.npz", x=x.numpy(), c=c.numpy())
    linear(m.pose, x[:n], y[:n], 0.15)
    measure(m, k, x[n:], y[n:])


@torch.no_grad()
def measure(m, k, x, y):
    pred = m.pose(x)
    print(
        k,
        "absolute axis error med,95",
        np.percentile(abs(pred.numpy() - y), [50, 95], axis=0).round(4),
        flush=True,
    )
    target = labels(y, k)
    flow = m.flow(pred).numpy()
    for name, p in [
        ("exact", m.flow(torch.tensor(y).float()).numpy()),
        ("estimated", flow),
    ]:
        err = np.linalg.norm(
            (p - target).reshape(len(y), 2, -1) * np.array([160, 120])[None, :, None],
            axis=1,
        )
        print(
            k,
            name,
            "grid px med,95,99",
            np.percentile(err, [50, 95, 99]).round(4),
            flush=True,
        )


def run():
    torch.manual_seed(709934)
    torch.backends.nnpack.set_flags(False)
    net = initialize()
    for k, m in enumerate([net.brain.adapt, net.act.adapt]):
        contrast(m)
        train(m, k)
        torch.save(m.state_dict(), C / f"reg{k}.pt")
    torch.save(net.state_dict(), C / "a02.pt")


if __name__ == "__main__":
    run()
