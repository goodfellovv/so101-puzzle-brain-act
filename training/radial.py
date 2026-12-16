"""Fit ACT action queries to continuous pick goals, retaining the empty-grip return."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.radial import Reach
from brain_act.skill_act import BLOCK, SkillACT
from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.free_grasp import MODES, raised_pick


def train(raised=False):
    def teacher(e, mode, r, theta, b):
        return raised_pick(e, mode, r, theta, b, raised)

    rng = np.random.default_rng(92315)
    torch.manual_seed(92315)
    s = Sim(render=False)
    s.reset("scatter_0")
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    net = SkillACT(0).double()
    state = torch.load("checkpoints/VLA2.pt", weights_only=True, mmap=True)["model"]
    net.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("pick.")})
    net.eval()
    reach = Reach()
    reach.origin.copy_(torch.from_numpy(e.pivot))
    reach.camera.copy_(torch.tensor(np.load("checkpoints/T10.npz")["projection"][1]))
    radii = torch.linspace(0.093, 0.284, 512)[:, None]
    labels = torch.bucketize(radii[:, 0], torch.tensor([0.145, 0.229]))
    opt = torch.optim.AdamW(reach.parameters(), lr=0.045)
    for it in range(300):
        logits = reach.selector((radii - 0.19) * 10)
        miss = logits.argmax(1) != labels
        if it % 20 == 0:
            print("selector", it, int(miss.sum()))
        if torch.equal(logits.argmax(1), labels):
            break
        opt.zero_grad()
        F.cross_entropy(logits, labels).backward()
        opt.step()
    with torch.no_grad():
        codes = torch.tensor([[0], [1], [2], [16]])
        net.goal[0].weight[:3].copy_(net.goal[0].weight[[2, 1, 0]].clone())
        z = net.decode(codes).flatten(0, 1)
        net.embed.weight.normal_(0, 0.43)
        net.embed.weight[:, [1, 3, 4]] = 0
        net.embed.bias.uniform_(-0.7, 0.7)
        beta = []
        valid = []
        for code, mode in enumerate((0, 2, 3)):
            prefix = "raised" if raised and mode == 0 else "pick"
            f = np.load(f"data/vla3/{prefix}{mode}.npz")
            x = f["x"]
            y = f["y"]
            lo, hi, _, _ = MODES[mode]
            center = (lo + hi) / 2
            span = (hi - lo) / 2
            reach.normalization[code] = torch.tensor(
                [center, span], dtype=torch.float64
            )
            slope = (
                teacher(e, mode, center, 1.0, 0.0)[:145]
                - teacher(e, mode, center, 0.0, 0.0)[:145]
            )
            x[:, 1] = rng.uniform(-1.15, 1.15, len(x))
            y += x[:, 1, None, None] * slope
            x[:, 0] = (x[:, 0] - center) / span
            features = net.sense(F.pad(torch.from_numpy(x), (0, 2)))
            beta.append(project(net, features, y))
            for _ in range(40):
                r = rng.uniform(lo, hi)
                t = rng.uniform(-1.12, 1.12)
                b = rng.uniform(-0.785, 0.785)
                a = teacher(e, mode, r, t, b)
                if a is not None:
                    valid.append((code, [(r - center) / span, t, b, 0.0, 0.0], a[:145]))
                else:
                    print("unavailable", mode, r, t, b)
        w = np.load("checkpoints/T10.npz")
        rx = rng.uniform(-2.2, 2.2, (160, 5))
        ry = np.einsum("bi,itj->btj", np.c_[np.ones(len(rx)), rx], w["recover"])
        beta.append(
            project(
                net,
                net.sense(torch.from_numpy(rx)),
                np.pad(ry, ((0, 0), (0, 93), (0, 0)), mode="edge"),
            )
        )
        coef = torch.linalg.pinv(z, rtol=1e-12) @ torch.cat(beta).flatten(1)
        net.control.weight.copy_(coef.view(len(coef), -1, 70).transpose(0, 1))
        err = []
        for code, x, y in valid:
            err.append(np.abs(net.predict([code], x) - y))
        print("held-out", len(err), "p50 p99 max", np.percentile(err, [50, 99, 100]))
        torch.save(
            {"reach": reach.state_dict(), "pick": net.state_dict()},
            "checkpoints/F09.pt" if raised else "checkpoints/F05.pt",
        )
    s.close()


def project(net, features, y):
    output = F.pad(torch.from_numpy(y), (0, 0, 0, net.steps * BLOCK - net.length))
    output = output.reshape(len(y), net.steps, -1).permute(1, 2, 0)
    return output @ torch.linalg.pinv(features, rtol=1e-9).T


if __name__ == "__main__":
    import sys

    train("--raised" in sys.argv)
