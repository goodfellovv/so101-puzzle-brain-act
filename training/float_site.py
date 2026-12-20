"""Offline placement preference labels and paired visual diagnostics."""

import numpy as np
import torch

from brain_act.adapted import load
from brain_act.floating import SiteHead
from floating_scene import remove_tape
from pixel_layout import layout, sample
from pixel_render import PixelSim
from robust_scene import Rig
from robust_scene import sample as lighting
from training.float_actions import BOUNDS
from training.float_data import BASE, OUT, frame, pose
from training.neural_priority import SITES


@torch.no_grad()
def fit(local=True):
    torch.manual_seed(693874)
    model = SiteHead()
    dest = torch.cartesian_prod(
        *[torch.linspace(*q, n) for q, n in zip(BOUNDS.T, (5, 33))]
    )
    from training.neural_destinations import SPOTS

    sep = (dest[:, None] - torch.tensor(SPOTS)).abs().amax(-1)
    model.parking.weight.copy_(((sep - 0.081) * 400).sigmoid().T)
    model.refine.weight.zero_()
    if local:
        spread = torch.cdist(dest, dest)
        model.refine.weight.copy_(-200 * (spread > 0.024).float())
    # Least squares with one-hot inputs reduces to empirical conditional means.
    target = torch.zeros(len(SITES), len(dest))
    for _ in range(32):
        p = SITES + torch.rand_like(SITES) * 0.008 - 0.004
        d = (p[:, None] - dest).abs()
        margin = d.amax(-1) + (0 if local else 0.09) * d.amin(-1)
        if local:
            target += (0.075 - margin).mul(210).sigmoid() + 0.06 * (0.105 - margin).mul(
                103
            ).sigmoid()
        else:
            target += (0.085 - margin).mul(175).sigmoid() + 0.12 * (0.112 - margin).mul(
                128
            ).sigmoid()
    model.support.weight.copy_(target / 32)
    # Imitate training utilities. The original source piece is lifted first.
    utility = torch.rand(8192, 4)
    vote = utility @ torch.tensor([-0.014 if local else -0.15, -1.0, -1.0, -1.0])
    temp = 144 if local else 112
    model.utility.weight.copy_(torch.linalg.lstsq(utility, vote).solution * temp)
    model.utility.bias.zero_()
    # Among sufficiently clear proposals, prefer short motions and low pitch error.
    center = torch.tensor([0.207, 0.008])
    model.prior.copy_(
        -temp
        * (((dest - center) / torch.tensor([0.034, 0.112])).square().sum(1) * 0.065)
    )
    sim = torch.randn(2048, len(dest)).mul(8).softmax(-1)
    model.readout.weight.copy_(
        torch.linalg.lstsq(sim.double(), sim.double() @ dest.double()).solution.T
    )
    risk = torch.linspace(0.01, 0.99, 128)
    z = torch.linalg.lstsq(
        torch.stack([risk, torch.ones_like(risk)], 1),
        14 * (risk - (0.824 if local else 0.994)),
    ).solution
    model.overlap[0].weight.fill_(z[0])
    model.overlap[0].bias.fill_(z[1])
    return model


@torch.inference_mode()
def validate(head, n=192):
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    brain = load(BASE).brain
    layout(s, 75269, 2, "виноград")
    records = []
    try:
        for i in range(n):
            p, f, y = sample(172343, i)
            pose(s, p, f, y)
            rig.apply(lighting(764348, i))
            a = frame(s)
            b = brain.adapt.correct(a, brain.adapt.encode(a))
            att, ix, *_ = brain.view(b[:, None].expand(-1, 2, -1, -1, -1))
            dst, _risk, mem = head(att, ix, torch.zeros(1, 166))
            assert torch.equal(head(att.flip(1), ix, mem)[0], dst)
            xy = dst[0].numpy()
            new = np.max(abs(p - xy), 1)
            old = np.max(abs(p - [0.24, 0]), 1)
            records.append(
                np.r_[xy, new.min(), new[1:].min(), old.min(), old[1:].min()]
            )
    finally:
        s.close()
    r = np.stack(records)
    print(
        "centers mm",
        np.round(
            np.array([r[:, :2].min(0), r[:, :2].max(0), r[:, :2].std(0)]) * 1000, 2
        ),
        flush=True,
    )
    print(
        "sites distinct to mm",
        len(np.unique(np.round(r[:, :2], 3), axis=0)),
        flush=True,
    )
    print(
        "free all/remaining vs fixed",
        (r[:, 2:] >= 0.068).sum(0),
        "of",
        len(r),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    import sys

    head = fit("--initial" not in sys.argv)
    torch.save(head.state_dict(), OUT / "site.pt")
    validate(head)
