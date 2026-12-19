"""Fit an absolute chunk decoder. Teacher trajectories and inverse kinematics are offline."""

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import ActionDecoder
from sim import Sim
from training.domain_pauses import compact
from training.neural_readout import C, axes
from training.pixel_motor import examples


def samples(s):
    spans = axes()
    norm = torch.zeros(3, 2)
    for code, x, y in examples(SimpleNamespace(norm=norm), s):
        if code in [1, 2, 3]:
            # Align motion examples with their latent demonstration codes.
            x[:, 0] = np.interp(x[:, 0], np.linspace(-1, 1, 25), spans[code - 1, 1])
            x[:, 2] *= 4 / np.pi
        if 4 <= code < 22:
            y = compact(torch.tensor(y)).numpy()
        yield code, x, y


def appearance(m):
    # Both visual evidence and aperture matter, with visual evidence decisive
    # for ambiguous measurements under load.
    obs = torch.rand(300, 3).softmax(-1)
    obs[:150] = torch.eye(3).repeat(50, 1)
    obs[150:] = torch.randn(150, 3).softmax(-1)
    q = torch.rand(300, 1) * 1.95 - 0.17
    y = (obs[:, 0] > 0.5 + 0.10 * q[:, 0]).long()
    opt = torch.optim.AdamW(m.appearance.parameters(), lr=0.15, weight_decay=0)
    for _ in range(500):
        p = m.appearance(torch.cat([obs, q], 1))
        opt.zero_grad()
        F.cross_entropy(p, y).backward()
        opt.step()
    with torch.no_grad():
        m.appearance.weight.mul_(6)
        m.appearance.bias.mul_(6)
        print("appearance", m.appearance.weight, m.appearance.bias)


def pairs(m, s, source=samples, guarded=False):
    for code, x, y in source(s):
        z = m.encode(torch.tensor(x).float()).detach().double().numpy()
        # The linear solve trains one layer jointly for visual conditions and poses.
        axes_ = (
            list(range(7))
            if code in (0, 58, 59)
            else [0, 1, 2, 3, *range(7, 39)]
            if code <= 3
            else [0, 1, *range(7, 39)]
            if code < 22
            else [0, 1]
        )
        blocks = (y.shape[1] + 15) // 16
        Y = np.pad(y, ((0, 0), (0, blocks * 16 - y.shape[1]), (0, 0)), mode="edge")
        w = np.zeros((90, Y.shape[1], 6))
        w[axes_] = np.linalg.lstsq(z[:, axes_], Y.reshape(len(z), -1), rcond=2.0e-5)[
            0
        ].reshape(len(axes_), -1, 6)
        pred = (z @ w[:39].reshape(39, -1)).reshape(Y.shape)
        err = np.abs(pred - Y)
        # Counterfactual demonstrations if the hand has closed without an object.
        # These targets are *only* used during training, along with regular examples.
        w[45:] = w[:45]
        if guarded or 1 <= code < 58 or code >= 60:
            end = 145 if code <= 3 else 288 if code < 22 else 94
            if guarded:
                end = Y.shape[1]
            w[45:, :end] = 0.0
            # Fit the absolute commands of the stop-and-open demonstration.
            rng = np.random.default_rng(4307)
            measured = rng.uniform(*s.model.actuator_ctrlrange.T, (300, 6))
            recovery = measured.copy()
            recovery[:, 5] = 0.5
            if guarded and code in (0, 58, 59):
                recovery[:, 5] = 0.85
            fit = np.linalg.lstsq(np.c_[np.ones(300), measured], recovery, rcond=None)[
                0
            ]
            w[[45, *range(84, 90)], :end] = fit[:, None, :]
            if guarded and code >= 22 and code not in (58, 59):
                # Empty, closed fingers while withdrawing: pause and open wider.
                wide = measured.copy()
                wide[:, 5] = 0.85
                fit = np.linalg.lstsq(np.c_[np.ones(300), measured], wide, rcond=None)[
                    0
                ]
                w[[45, *range(84, 90)], 94:end] = fit[:, None, :]
        if code in (0, 1, 2, 3, 4, 11, 22, 57, 58, 59):
            print(
                "action",
                code,
                "p99 max",
                np.round(np.percentile(err, [99, 100]), 7),
                flush=True,
            )
        yield code, w.reshape(90, blocks, -1).transpose(1, 2, 0), x, Y


def train(m, source=samples, name="actions.pt", guarded=False):
    appearance(m)
    sim = Sim(render=False)
    keys = []
    weights = []
    tests = []
    try:
        for code, beta, x, y in pairs(m, sim, source, guarded):
            keys.extend([(code, i) for i in range(len(beta))])
            weights.extend(beta)
            tests.append((code, x, y))
    finally:
        sim.close()
    print("queries", len(keys), flush=True)
    mode, pos = torch.tensor(keys).T
    mode = F.one_hot(mode, 64).float()
    pos = F.one_hot(pos, 18).float()
    beta = torch.tensor(np.array(weights)).float()
    print("maximum coefficient", float(beta.abs().max()), flush=True)
    readout = nn.Linear(64, 96)
    opt = torch.optim.AdamW(
        [
            *m.attend.parameters(),
            *m.intent.parameters(),
            *m.position.parameters(),
            m.memory,
            *readout.parameters(),
        ],
        lr=0.003,
    )
    for it in range(115):
        ix = torch.randint(len(mode), (128,))
        h = m.decode(mode[ix], pos[ix])
        loss = F.smooth_l1_loss(readout(h), beta[ix, :, 0], beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        phi = m.expand(m.decode(mode, pos)).double().numpy()
        inv = np.linalg.pinv(phi, rcond=1e-9)
        k = inv @ beta.flatten(1).double().numpy()
        m.commands.weight.copy_(torch.tensor(k.reshape(896, 96, 90).transpose(1, 0, 2)))
        q = torch.tensor([[0.0, -0.25, 0.25, 1.55, 0, 0.08]])
        errors = []
        changes = []
        for i, (code, part) in enumerate(keys):
            _, x, y = tests[code]
            ix = np.arange(0, len(x), max(1, len(x) // 12))
            z = torch.tensor(x[ix]).float()
            g = q.repeat(len(ix), 1)
            g[:, 5] = 0.3
            got = m(
                mode[i : i + 1].expand(len(ix), -1),
                pos[i : i + 1].expand(len(ix), -1),
                z,
                torch.tensor([[-6.0, 6.0, -6.0]]).expand(len(ix), -1),
                g,
            )
            errors.extend(abs(y[ix, part * 16 : (part + 1) * 16] - got.numpy()).ravel())
            if part == 3 and 4 <= code < 58:
                a = m(
                    mode[i : i + 1],
                    pos[i : i + 1],
                    z[:1],
                    torch.tensor([[-6.0, 6.0, -6.0]]),
                    q,
                )
                b = m(
                    mode[i : i + 1],
                    pos[i : i + 1],
                    z[:1],
                    torch.tensor([[6.0, -6.0, -6.0]]),
                    q,
                )
                changes.append(float((a - b).abs().max()))
        print(
            "fused error",
            np.percentile(errors, [50, 95, 99, 100]),
            "visual difference",
            np.median(changes),
        )
        torch.save(m.state_dict(), C + name)


if __name__ == "__main__":
    torch.manual_seed(34983)
    net = ActionDecoder()
    train(net)
