"""Scene-level DAgger on held development observations and partial synthetic images."""

import gc

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import load
from pixel_render import PixelSim
from training.neural_competition import proposals
from training.neural_partial import partial
from training.neural_priority import SITES
from training.neural_probe import image
from training.neural_readout import C
from training.neural_top import collect as top_data
from training.pixel_data import ROOT


@torch.no_grad()
def collect(net, n=640):
    q = np.load(ROOT / "lattice.npz")["q"]
    env = PixelSim()
    x = torch.empty(2, n + 257, 3, 160, 160, dtype=torch.uint8)
    target = []

    def record(i, state=None):
        top = image(env.frames(["top"])["top"])
        fused = net.brain.view.fuse(top[:, None].expand(-1, 2, -1, -1, -1))
        x[0, i] = torch.round(fused[0] * 255).byte()
        wrist = []
        for j in range(2):
            if state is None:
                env.data.qpos[:6] = q[j]
            else:
                env.data.qpos[:] = state[j]
            mujoco.mj_forward(env.model, env.data)
            wrist.append(image(env.frames(["wrist"])["wrist"]))
        fused = net.act.attention.fuse(torch.stack(wrist, 1))
        x[1, i] = torch.round(fused[0] * 255).byte()

    try:
        for i, (p, _, _, k) in enumerate(partial(env, n, 1567562)):
            record(i)
            target.append(np.c_[p / 0.002 - [10, -80], np.full(4, k)])
            if i % 160 == 159:
                print("data", i + 1, flush=True)
        for i, (p, _, _, k) in enumerate(partial(env)):
            record(n + i)
            target.append(np.c_[p / 0.002 - [10, -80], np.full(4, k)])
        log = np.load("outputs/neural/dev-n41/dev6.npz")
        state = log["qpos"][[2570, 2610, 2650]]
        env.reset("scatter_0")
        env.data.qpos[:] = state[0]
        mujoco.mj_forward(env.model, env.data)
        record(-1, state[1:])
        p = state[0, 6:].reshape(4, 7)[:, :2]
        target.append(np.c_[p / 0.002 - [10, -80], np.zeros(4)])
    finally:
        env.close()
    # Pixel-space origins of the two axes are different.
    y = torch.tensor(np.stack(target), dtype=torch.float32)
    torch.save((x, y), "outputs/neural/partial-data.pt")
    return x, y


@torch.no_grad()
def check(m, x, y):
    results = []
    for batch in x.split(12):
        att, ix, h = m.sparse((batch.float() / 255 - 0.55) * 3)
        xy = att @ (SITES[ix] + 0.008 * h[:, :, 1:3])
        results.append(xy)
    d = (torch.cat(results) - y[:, :, :2] * 0.002 - y.new_tensor([0.02, -0.16])).norm(
        dim=-1
    ) * 1000
    return d


@torch.no_grad()
def reference(m, kind):
    if kind == 0:
        x, y = top_data(m, count=0)
        return x[:-1], y[:-1]
    raw = np.load(ROOT / "wrist.npy", mmap_mode="c")[-64:]
    y = torch.tensor(np.load(ROOT / "labels.npy")[-64:], dtype=torch.float32)
    frames = torch.from_numpy(raw).permute(0, 1, 4, 2, 3)
    x = torch.cat([m.fuse(b.float() / 255) for b in frames.split(8)])
    return (x * 255).round().byte(), y


def refine(m, kind, x, y):
    hold = x[640:]
    truth = y[640:]
    valid = torch.arange(4)[None, :] >= truth[:-1, :, 2]
    bx, by = reference(m, kind)
    train = torch.cat([torch.arange(640), torch.full((16,), 896)])
    patches, scores, d = proposals(m, x[train], y[train])
    pos = torch.exp(-d.square() / 8)
    opt = torch.optim.AdamW(m.identify.parameters(), lr=0.00022)
    for it in range(401):
        if it % 40 == 0:
            err = check(m, hold, truth)
            ref = check(m, bx, by)
            hit = int((err[:-1][valid] < 3).sum())
            prior = int((ref < 3).sum())
            print(
                "kind",
                kind,
                "step",
                it,
                "valid",
                hit,
                "/",
                int(valid.sum()),
                "prior",
                prior,
                "hard",
                err[-1].numpy().round(2),
                flush=True,
            )
            if (
                hit >= valid.sum() * 0.99
                and prior >= [370, 249][kind]
                and (err[-1] < 3).all()
            ):
                torch.save(m.identify.state_dict(), C + f"identity{kind}.pt")
                return
        if it == 400:
            break
        j = torch.randint(len(train), (24,))
        logits = m.identify(patches[j])
        e = logits.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
        z = scores[j, None, :] + 3 * e.transpose(1, 2)
        dis, idx = d[j].min(1)
        local = F.nll_loss(e.flatten(0, 1), idx.flatten(), reduction="none")
        weight = pos[j]
        good = weight.amax(-1) > 0.09
        target = weight[good]
        loss = (
            F.cross_entropy(z[good] * 2, target / target.sum(-1, True))
            + 0.8 * local[dis.flatten() < 3.8].mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()


if __name__ == "__main__":
    import sys

    torch.manual_seed(915387)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "reposition.pt")
    x, y = (
        collect(net)
        if "cached" not in sys.argv
        else torch.load("outputs/neural/partial-data.pt", weights_only=True)
    )
    gc.collect()
    for k, m in enumerate([net.brain.view, net.act.attention]):
        refine(m, k, x[k], y)
