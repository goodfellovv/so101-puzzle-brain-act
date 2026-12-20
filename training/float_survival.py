"""Estimate prior destination logits from successful four-release training sequences."""

import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from training.float_data import DATA, OUT, frame
from training.float_quality import fit_quality, probability
from training.float_teacher import BOUNDS


def estimate(points, chains):
    # Regularized logistic labels at each of 21 anchor sites, then interpolate.
    count = chains[:, :, -1, -4:].all(-1).sum(-1)
    failure = (len(chains[0]) - count + 1) / (len(chains[0]) + 3)
    anchors = np.stack(
        np.meshgrid(*[np.linspace(*x, n) for x, n in zip(BOUNDS.T, (3, 7))]), -1
    ).reshape(-1, 2)
    diff = (np.asarray(points)[:, None] - anchors[None]) / (np.ptp(BOUNDS, 0) / [2, 6])
    values = np.prod(np.maximum(0, 1 - np.abs(diff)), axis=2)
    return values @ failure


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    data = np.load(DATA / "workspace.npy")
    chains = np.load(DATA / "chains.npy")
    model = fit_quality(data)
    pts = model.readout.weight.T.contiguous().numpy()
    penalty = 0.83 * estimate(pts, chains) + 0.42 * probability(pts, data)
    model.prior.mul_(0.07).sub_(144 * torch.tensor(penalty))
    brain = load(OUT / "f26.pt").brain
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    photos = []
    try:
        for i in range(96):
            layout(s, 4957781, i, "банан")
            raw = s.data.qpos[6:].reshape(-1, 7)[:, :2].copy()
            rig.apply(sample(5918327, i))
            a = frame(s)
            b = brain.adapt.correct(a, brain.adapt.encode(a))
            att, ix, *_ = brain.view(b[:, None].expand(-1, 2, -1, -1, -1))
            rows = []
            for net in [brain.site, model]:
                site, risk, _mem = net(att, ix, torch.zeros(1, 166))
                xy = site[0].numpy()
                dist = np.abs(raw - xy).max(-1)
                req = (
                    brain.temporary.request(
                        torch.cat([risk[:, :, 0], torch.zeros(1, 8)], 1)
                    )
                    .argmax()
                    .item()
                )
                outstanding = (dist[1:] < 0.068) & (np.arange(1, 4) != req)
                rows.append(np.r_[xy, dist[1:].min(), req < 4, outstanding.any()])
            photos.append(rows)
    finally:
        s.close()
    photos = np.stack(photos)
    for name, r in zip(["f21", "f34"], photos.transpose(1, 0, 2)):
        p = r[:, :2]
        print(
            name,
            "predicted risk",
            estimate(p, chains).mean(),
            "free",
            np.sum(r[:, 2] >= 0.068),
            "requests",
            int(r[:, 3].sum()),
            "unsafe",
            int(r[:, 4].sum()),
            "span",
            np.ptp(p, axis=0) * 1e3,
            "unique mm",
            len(np.unique(p.round(3), axis=0)),
            flush=True,
        )
    np.save(DATA / "pair_sites.npy", photos[:, :, :2])
    torch.save(model.state_dict(), OUT / "survival.pt")


if __name__ == "__main__":
    run()
