"""Fit prior attention from measured training drop quality. No simulator state at inference."""

import numpy as np
import torch

from brain_act.adapted import load
from floating_scene import remove_tape
from pixel_layout import layout, sample
from pixel_render import PixelSim
from robust_scene import Rig
from robust_scene import sample as lighting
from training.float_data import BASE, DATA, OUT, frame, pose
from training.float_site import fit
from training.float_teacher import BOUNDS
from training.neural_priority import SITES


def probability(points, data):
    # First-order spline least-squares estimator with the nine measured knots.
    # At the control points the coefficients equal the empirical cell miss rates.
    labels = (np.linalg.norm(data[:, -2:], axis=1) > 2).astype(float)
    one_hot = np.eye(9)[data[:, 0].astype(int)]
    empirical = np.linalg.lstsq(one_hot, labels, rcond=None)[0]
    knots = data[:9, 3:5]
    relative = (points[:, None, :] - knots[None, :, :]) / (np.ptp(BOUNDS, 0) / 2)
    return np.prod(np.maximum(0, 1 - np.abs(relative)), axis=2) @ empirical


@torch.no_grad()
def fit_quality(data):
    model = fit()
    # Joint supervision: preference for low failure rates, and a short path if tied.
    dest = model.readout.weight.T.contiguous()
    risk = probability(dest.numpy(), data)
    prior = model.prior.double() * 0.19 - 144 * torch.tensor(risk) * 1.48
    model.prior.copy_(prior)
    p = SITES
    values = torch.zeros(len(p), len(dest))
    for _ in range(32):
        jitter = p + torch.rand_like(p) * 0.008 - 0.004
        margin = (jitter[:, None] - dest).abs().amax(-1)
        values += ((0.073 - margin) * 322).sigmoid() + 0.064 * (
            (0.091 - margin) * 120
        ).sigmoid()
    model.support.weight.copy_(values / 32)
    samples = torch.linspace(0.01, 0.99, 128)
    beta = torch.linalg.lstsq(
        torch.stack([samples, torch.ones_like(samples)], 1), 14 * (samples - 0.702)
    ).solution
    model.overlap[0].weight.fill_(beta[0])
    model.overlap[0].bias.fill_(beta[1])
    return model


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    data = np.load(DATA / "workspace.npy")
    heads = [fit(), fit_quality(data)]
    brain = load(BASE).brain
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    layout(s, 75269, 2, "виноград")
    records = [[], []]
    try:
        for i in range(192):
            p, f, y = sample(172343, i)
            pose(s, p, f, y)
            rig.apply(lighting(764348, i))
            a = frame(s)
            b = brain.adapt.correct(a, brain.adapt.encode(a))
            att, ix, *_ = brain.view(b[:, None].expand(-1, 2, -1, -1, -1))
            for head, log in zip(heads, records, strict=True):
                dst, risk, mem = head(att, ix, torch.zeros(1, 166))
                assert torch.equal(head(att.flip(1), ix, mem)[0], dst)
                xy = dst[0].numpy()
                dist = np.abs(p - xy).max(1)
                req = (
                    brain.temporary.request(
                        torch.cat([risk[:, :, 0], torch.zeros(1, 8)], 1)
                    )
                    .argmax()
                    .item()
                )
                unsafe = dist[1:] < 0.068
                after = unsafe & (np.arange(1, 4) != req)
                log.append(np.r_[xy, dist[1:].min(), req < 4, after.any()])
    finally:
        s.close()
    for name, r in zip(["f10", "f21"], records, strict=True):
        arr = np.stack(r)
        sites = arr[:, :2]
        print(
            name,
            "risk",
            probability(sites, data).mean().round(5),
            "free",
            np.sum(arr[:, 2] >= 0.068),
            "requests",
            arr[:, 3].sum(),
            "unsafe remaining",
            arr[:, 4].sum(),
            flush=True,
        )
        print(
            name,
            "range mm",
            np.ptp(sites, axis=0) * 1000,
            "unique",
            len(np.unique(np.round(sites, 3), axis=0)),
            flush=True,
        )
    torch.save(heads[1].state_dict(), OUT / "quality.pt")


if __name__ == "__main__":
    run()
