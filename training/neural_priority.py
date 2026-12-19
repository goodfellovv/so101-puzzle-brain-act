"""Imitate a clearance-aware training objective. No search in either network."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import load
from pixel_layout import sample
from training.neural_readout import C
from training.neural_top import collect

CELLS = torch.tensor(
    [[0.2195, 0.0205], [0.2605, 0.0205], [0.2195, -0.0205], [0.2605, -0.0205]]
)
SITES = (
    torch.stack(
        torch.meshgrid(torch.arange(34), torch.arange(34), indexing="xy"), -1
    ).reshape(-1, 2)
    * 4
    + 13.5
) * 0.002 + torch.tensor([0.02, -0.16])


def clearance(p):
    return (p.unsqueeze(-2) - CELLS).abs().amax(-1)


def train(m, radius):
    # Value vectors for the fixed receptive fields are soft occupancy labels.
    target = (radius - clearance(SITES)).mul(245).sigmoid()
    m.occupation.weight.data.copy_(target)
    perm = torch.tensor(list(permutations(range(4))))
    ranks = perm.argsort(1)
    later = (ranks[:, :, None] > ranks[:, None, :]).float()
    pref = torch.triu(torch.ones(4, 4), diagonal=1)
    opt = torch.optim.AdamW(m.select.parameters(), lr=0.006)
    for it in range(1500):
        p = torch.rand(384, 4, 2) * 0.24 + torch.tensor([0.10, -0.12])
        done = torch.rand(384, 4) < 0.37
        skip = torch.rand(384, 4) < 0.05
        complete = done | skip
        free = ~complete
        valid = free[:, None, :] & free[:, :, None]
        d = clearance(p)
        margin = (0.053 - d).mul(300).sigmoid()
        direct = (0.044 - d).mul(490).sigmoid()
        cost = (margin * 7 + direct * 12 + 0.20 * pref) * valid
        total = cost.flatten(1) @ later.flatten(1).T
        total += complete.float()[:, perm[:, 0]] * 85
        first = perm[total.argmin(1), 0]
        first[complete.all(1)] = 4
        status = torch.cat([done, skip], 1).float()
        status = status * 0.78 + torch.rand_like(status) * 0.22
        jitter = torch.rand_like(p) * 0.008 - 0.004
        enc = ((radius - clearance(p + jitter)) * 245).sigmoid()
        pred = m.select(torch.cat([enc.flatten(1), status], 1))
        opt.zero_grad()
        F.cross_entropy(pred, first).backward()
        opt.step()
        if it == 1100:
            opt.param_groups[0]["lr"] = 0.0015


@torch.inference_mode()
def count(m, p, occ, status, steps):
    done = status.clone()
    risk = torch.zeros(3)
    for _ in range(steps):
        scores = m.select(torch.cat([occ.flatten(1), done, torch.zeros_like(done)], 1))
        sel = scores.argmax(-1)
        ix = torch.arange(len(sel))
        if (sel == 4).any() or (done[ix, sel] > 0).any():
            raise ValueError("early stop or completed cube selected")
        done[ix, sel] = 1.0
        d = clearance(p)[ix, :, sel]
        near = d.masked_fill(done.bool(), 1.0).amin(1)
        risk += (near[:, None] < torch.tensor([0.045, 0.054, 0.062])).sum(0)
    return risk.int()


@torch.inference_mode()
def metrics(m, top, y):
    p = torch.tensor(np.stack([sample(193640, j)[0] for j in range(256)])).float()
    ix = torch.cdist(p, SITES).argmin(-1)
    full = count(m, p, m.occupation(ix), torch.zeros(len(p), 4), 4)
    enc = []
    for batch in top.split(8):
        attention, ix, _ = m.view.sparse((batch.float() / 255 - 0.55) * 3)
        enc.append(attention @ m.occupation(ix))
    occ = torch.cat(enc)
    actual = y[:, :, :2] * 0.002 + torch.tensor([0.02, -0.16])
    first = count(m, actual[-97:-1], occ[-97:-1], torch.zeros(96, 4), 1)
    done = (actual - CELLS).norm(dim=-1) < 0.002
    valid = done.any(1).nonzero().flatten()[:192]
    partial = count(m, actual[valid], occ[valid], done[valid].float(), 1)
    # No requests for skipped objects and no premature stops on extreme labels.
    state = torch.randint(2, (8000, 8)).float()
    context = occ[torch.randint(len(occ), (len(state),))].flatten(1)
    sel = m.select(torch.cat([context, state], 1)).argmax(1)
    flags = state[:, :4].bool() | state[:, 4:].bool()
    bad = torch.where(sel == 4, ~flags.all(1), flags[torch.arange(len(sel)), sel % 4])
    print(
        "full",
        full.tolist(),
        "first",
        first.tolist(),
        "partial",
        len(valid),
        partial.tolist(),
        "bad",
        int(bad.sum()),
        flush=True,
    )
    return full, first, partial, int(bad.sum())


if __name__ == "__main__":
    torch.manual_seed(516930)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "n17.pt")
    top, y = collect(net.brain.view)
    old = metrics(net.brain, top, y)
    m = deepcopy(net.brain)
    train(m, 0.052)
    new = metrics(m, top, y)
    if new[0][1] <= 0.8 * old[0][1] and new[1][0] <= old[1][0] and new[3] == 0:
        net.brain = m
        torch.save(net.state_dict(), C + "priority.pt")
    else:
        print("not selected")
