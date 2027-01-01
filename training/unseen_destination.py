"""Learn the activity and site prior offline on scene candidates with clearance noise."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from evaluate import checksum
from pixel_layout import sample
from reference_policy import load
from sim import CELL_CENTERS
from training.kit_data import prepare
from training.neural_priority import SITES
from training.unseen_grip_data import DATA, MODELS

CORNERS = torch.tensor(CELL_CENTERS)
OUT = MODELS / "u28.pt"


def physical_cost(x, dev):
    points = np.load(DATA / ("scatter-dev.npy" if dev else "scatter.npy"))
    observed = [(points[:, 4:6], points[:, -1])]
    if dev:
        held = np.load(DATA / "depth-rgb.npy")[:, 0]
        observed.append((held[:, 2:4], held[:, -1]))
    else:
        for i in [0, 1]:
            held = np.load(f"data/closed/landing-learn-compare-{i}.npy")
            observed.append((held[:, 3:5], held[:, -1]))
    examples, labels = (
        torch.tensor(np.concatenate(g), dtype=torch.float32)
        for g in zip(*observed, strict=True)
    )
    scale = torch.tensor([0.007, 0.017])
    w = (-0.5 * torch.cdist(x / scale, examples / scale).square()).exp()
    return (w @ (1 - labels) + 10 * (1 - labels).mean()) / (w.sum(1) + 10)


@torch.no_grad()
def fit(old):
    torch.manual_seed(4083159)
    net = deepcopy(old)
    dest = net.location.weight.T.contiguous()
    risk = physical_cost(dest, False)
    # The observed failure likelihood replaces most of the nominal prior.
    net.prior.copy_(0.25 * old.prior - 160 * risk)
    net.support.weight.zero_()
    net.footprint.weight.zero_()
    # Fit expected occupancy to noisy visual keys. The target distribution
    # includes both the footprint of a cube and the space occupied by fingers.
    areas = dest[None] + CORNERS[:, None]
    for _ in range(24):
        p = SITES + torch.randn_like(SITES) * 0.0032
        dist = (p[:, None, None] - areas).abs().amax(-1)
        clearance = torch.rand(len(p), 1, 1) * 0.024 + 0.052
        loss = (dist < clearance).float() + 0.55 * (dist < 0.049)
        net.footprint.weight.add_(loss.flatten(1) / 24)
        wide = (p[:, None] - dest).abs().amax(-1)
        net.support.weight.add_(((0.093 - wide) * 185).sigmoid() / 24)
    return net


def sample_groups(seed=5179034, n=2048):
    rng = np.random.default_rng(seed)
    p = np.stack([sample(seed, i)[0] for i in range(n)])
    tokens = (
        np.rint((p + rng.normal(0, 0.002, p.shape) - [0.047, -0.133]) / 0.008)
        .astype(int)
        .clip(0, 33)
    )
    index = tokens[:, :, 0] + 34 * tokens[:, :, 1]
    ids = np.stack(
        [
            np.r_[rng.permutation(4)[:k], 4 + rng.choice(8, 4 - k, replace=False)]
            for k in 1 + np.arange(n) % 4
        ]
    )
    ids = np.take_along_axis(ids, rng.random(ids.shape).argsort(1), axis=1)
    true = torch.tensor(ids, dtype=torch.long)
    available = F.one_hot(true, 12).amax(1)[:, :4].float()
    signal = torch.tensor(rng.uniform(0.82, 1.0, size=(n, 4, 1)), dtype=torch.float32)
    belief = signal * F.one_hot(true, 12) + (1 - signal) / 12
    return (
        torch.tensor(p).float(),
        true,
        torch.tensor(index),
        belief,
        available[:, None],
        torch.eye(3)[:1].expand(n, -1),
    )


def metrics(b, model, batch):
    xy, ids, ix, belief, avail, k = batch
    where = model(belief, ix, k, avail)
    site = where[:, :2]
    selected = (where[:, None, 2:] @ belief).reshape(-1, 3, 4)
    pref = (k[:, None] @ selected)[:, 0]
    scores = torch.stack(
        [torch.zeros_like(pref), torch.zeros_like(pref), pref, avail[:, 0]], -1
    )
    pick = b.outcome(scores[:, None], torch.zeros(len(k), 4, 12))[0][:, 0].argmax(1)
    item = k.argmax(1)[:, None] * 4 + pick[:, None]
    lifted = ids == item
    wanted = (F.one_hot(ids, 12).amax(1).reshape(-1, 3, 4) * k[:, :, None]).sum(1) > 0
    delta = (xy[:, :, None] - (site[:, None] + CORNERS)[:, None]).abs().amax(-1)
    gap = delta.masked_fill(lifted[:, :, None] | ~wanted[:, None], 1.0).amin((1, 2))
    valid = lifted.any(1) & (pick < 4)
    keep = wanted.any(-1)
    out = torch.stack([gap, (~valid).float(), physical_cost(site, True), *site.T], -1)
    return out[keep]


def results(measures):
    stats = []
    for group in measures:
        x = torch.cat(group)
        values = (
            int((x[:, 0] < 0.065).sum()),
            int((x[:, 0] < 0.050).sum()),
            int(x[:, 1].sum()),
            float(x[:, 2].mean()),
        )
        stats.append(values)
        print(
            "n",
            len(x),
            "under65/50, incorrect first, release risk",
            values,
            "distinct mm sites",
            len((x[:, 3:] * 1000).round().unique(dim=0)),
            flush=True,
        )
    old, new = stats
    ok = (
        new[0] <= old[0] * 0.8
        and new[1] <= old[1]
        and new[2] <= old[2]
        and new[3] <= old[3] + 0.005
    )
    print("passed", ok, flush=True)
    return ok


@torch.no_grad()
def run():
    prepare()
    # The public U22 example and U20-dev share the same scene selection weights.
    base = MODELS / "u20-dev.pt"
    b = load(base if base.is_file() else MODELS / "u22.pt").brain
    new = fit(b.site)
    if OUT.exists():
        raise FileExistsError(OUT)
    torch.save(new.state_dict(), OUT)
    print("candidate", checksum(OUT), flush=True)
    batch = sample_groups()
    measures = [[], []]
    for i in range(0, len(batch[0]), 64):
        part = [v[i : i + 64] for v in batch]
        for j, model in enumerate((b.site, new)):
            measures[j].append(metrics(b, model, part))
    results(measures)


if __name__ == "__main__":
    run()
