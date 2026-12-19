"""Learn priorities and availability separately, fold hidden units into one MLP."""

from copy import deepcopy
from itertools import permutations

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import load, mlp
from pixel_layout import sample
from training.neural_priority import CELLS, SITES, clearance, count, metrics
from training.neural_readout import C
from training.neural_top import collect


def fit():
    available = mlp(8, 24, 5)
    opt = torch.optim.AdamW(available.parameters(), lr=0.019)
    for it in range(650):
        flags = torch.randint(2, (512, 8)).float()
        done = torch.maximum(flags[:, :4], flags[:, 4:])
        target = torch.cat([-done, -0.55 * torch.ones(512, 1)], 1)
        x = flags.clone()
        x[:, :4] = flags[:, :4] * 0.78 + torch.rand(512, 4) * 0.22
        opt.zero_grad()
        F.mse_loss(available(x), target).backward()
        opt.step()
    return available.eval()


def train(m, radius=0.049):
    target = (radius - clearance(SITES)).mul(245).sigmoid()
    m.occupation.weight.data.copy_(target)
    perm = torch.tensor(list(permutations(range(4))))
    ranks = perm.argsort(1)
    later = (ranks[:, :, None] > ranks[:, None, :]).float()
    pref = torch.triu(torch.ones(4, 4), diagonal=1)
    status_net = fit()
    rank = mlp(24, 40, 5)
    opt = torch.optim.AdamW(rank.parameters(), lr=0.008)
    for it in range(1950):
        p = torch.rand(384, 4, 2) * 0.24 + torch.tensor([0.10, -0.12])
        done = torch.rand(384, 4) < 0.37
        skip = torch.rand(384, 4) < 0.09
        complete = done | skip
        free = ~complete
        valid = free[:, None, :] & free[:, :, None]
        d = clearance(p)
        margin = (0.054 - d).mul(270).sigmoid()
        direct = (0.045 - d).mul(500).sigmoid()
        cost = (margin * 6 + direct * 12 + 0.16 * pref) * valid
        total = cost.flatten(1) @ later.flatten(1).T
        blocked = (direct * valid * pref.add(pref.T)).amax(1)
        total += blocked[:, perm[:, 0]] * 22
        total += complete.float()[:, perm[:, 0]] * 300
        first = perm[total.argmin(1), 0]
        first[complete.all(1)] = 4
        status = torch.cat([done, skip], 1).float()
        status[:, :4] = status[:, :4] * 0.82 + torch.rand(384, 4) * 0.18
        jitter = torch.rand_like(p) * 0.008 - 0.004
        enc = ((radius - clearance(p + jitter)) * 245).sigmoid()
        pred = rank(torch.cat([enc.flatten(1), status], 1))
        z = pred + 40 * status_net(status).detach()
        opt.zero_grad()
        loss = F.cross_entropy(z, first) + 0.00035 * pred.square().mean()
        loss.backward()
        opt.step()
        if it == 1550:
            opt.param_groups[0]["lr"] = 0.0018
    with torch.no_grad():
        m.select[0].weight.copy_(
            torch.cat([rank[0].weight, F.pad(status_net[0].weight, (16, 0))])
        )
        m.select[0].bias.copy_(torch.cat([rank[0].bias, status_net[0].bias]))
        m.select[2].weight.copy_(
            torch.cat([rank[2].weight, 40 * status_net[2].weight], 1)
        )
        m.select[2].bias.copy_(rank[2].bias + 40 * status_net[2].bias)


@torch.inference_mode()
def heldout(m):
    p = torch.tensor(np.stack([sample(991417, i)[0] for i in range(192)])).float()
    done = torch.eye(4).repeat(48, 1)
    p[done.bool()] = CELLS.repeat(48, 1)
    occ = m.occupation(torch.cdist(p, SITES).argmin(-1))
    print(
        "extra 192 simulated partial states",
        count(m, p, occ, done, 1).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(366731)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "n17.pt")
    top, y = collect(net.brain.view)
    old = metrics(net.brain, top, y)
    heldout(net.brain)
    m = deepcopy(net.brain)
    train(m)
    new = metrics(m, top, y)
    heldout(m)
    if new[0][1] <= 0.8 * old[0][1] and new[1][0] <= old[1][0] and new[3] == 0:
        net.brain = m
        torch.save(net.state_dict(), C + "priority.pt")
    else:
        print("not selected")
