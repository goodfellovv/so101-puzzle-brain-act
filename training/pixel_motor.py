"""Supervised ACT training on demonstrations, no pretrained model inputs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.pixel import BLOCK, PixelACT
from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.fit_motors import joint_labels
from training.free_grasp import MODES, raised_pick
from training.pixel_data import VIEWS
from training.pixel_grasp import fit


def examples(m, s):
    s.reset("scatter_0")
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    rng = np.random.default_rng(95290)
    q = rng.uniform(*s.model.actuator_ctrlrange.T, (80, 6))
    # Show the camera approach and the retreat from diverse starting joints.
    yield (
        0,
        q,
        np.array(
            [
                joint_labels(
                    p, (VIEWS[0], 26), (VIEWS[0], 14), (VIEWS[1], 26), (VIEWS[1], 14)
                )
                for p in q
            ]
        ),
    )
    for code, (i, file) in enumerate(
        [(0, "vla3/raised0"), (2, "vla3/pick2"), (3, "transfer/lift")]
    ):
        lo, hi = MODES[i][:2]
        center, width = (lo + hi) / 2, (hi - lo) / 2
        m.norm[code] = torch.tensor([center, width])
        data = np.load(f"data/{file}.npz")
        x, y = data["x"], data["y"]
        slope = (
            raised_pick(e, i, center, 1.0, 0.0, True)[:145]
            - raised_pick(e, i, center, 0.0, 0.0, True)[:145]
        )
        x[:, 1] = rng.uniform(-1.6, 1.6, len(x))
        y += x[:, 1, None, None] * slope
        # The second observation precedes the wrist approach in these demonstrations.
        y[:, :30] = np.array([joint_labels(VIEWS[1], (a[29], 30)) for a in y])
        x[:, 0] = (x[:, 0] - center) / width
        yield code + 1, np.pad(x, ((0, 0), (0, 3))), y
    # Archived supervised action examples, no network weights.
    for index in (1, 2):
        data = np.load(f"data/hierarchy/motor{index}.npz")
        for goal, y in zip(data["goal"], data["y"]):
            if index == 1:
                if goal[0] not in [0, 1, 2, 16, 17, 18]:
                    continue
                code = 4 + [0, 1, 2, 16, 17, 18].index(goal[0]) * 3 + goal[1]
            else:
                code = 22 + goal[0] * 9 + goal[1] * 3 + goal[2]
            yield code, np.pad(data["x"], ((0, 0), (0, 5))), y
    yield 58, q, np.array([joint_labels(p, (e.home, 40), (e.home, 12)) for p in q])
    yield 59, q, np.tile(e.home, (len(q), 16, 1))


def events(m, turn_ticks=316):
    # Distil the transition margin at each boundary, including failed grasps.
    x, y = [], []
    for family, duration in enumerate([80, 145, turn_ticks, 156, 52, 16]):
        for age in range(duration + 1):
            for jaw in [-0.15, 0.3, 0.49]:
                scores = np.full(6, age - 2000.0)
                scores[0] = 0
                scores[2] += age
                t = age - duration + 0.5
                if family == 0:
                    scores[1] = age - 39.5
                    scores[2] = scores[1] + t
                elif family in (1, 2):
                    scores[3] = t
                    scores[4] = t
                else:
                    scores[5] = t
                scores[3] += jaw - 0.155
                scores[4] -= jaw - 0.155
                x.append(np.r_[np.eye(6)[family], jaw, age])
                y.append(scores)
    weight = np.linalg.lstsq(x, y, rcond=None)[0].T
    # Clean up numerical zeros of inactive class columns in the least-squares fit.
    m.event.weight.data.copy_(torch.tensor(weight))
    m.event.bias.data.zero_()
    pred = m.event(torch.tensor(np.array(x)).float()).argmax(1)
    if np.any(pred.numpy() != np.argmax(y, axis=1)):
        raise ValueError("unlearned boundaries")


def train(m, shorten=False):
    sim = Sim(render=False)
    m.bounds.copy_(torch.tensor(sim.model.actuator_ctrlrange.T))
    events(m, 288 if shorten else 316)
    fit(
        m.region,
        [
            ([(r - 0.19) * 10], int(r >= 0.145) + int(r >= 0.229))
            for r in np.linspace(0.09, 0.29, 256)
        ],
    )
    # Linear positional encoding fit to the training lattice.
    ij = np.random.default_rng(58).uniform(0, 160, (256, 2))
    basis = np.linalg.lstsq(
        np.c_[ij, np.ones(len(ij))],
        (ij + [10, -80]) * 0.002 - [0.0388353, 0],
        rcond=None,
    )[0]
    m.basis.copy_(torch.from_numpy(basis))
    dec = m.decoder
    keys, coeffs = [], []
    try:
        for code, x, y in examples(m, sim):
            if shorten and 4 <= code < 22:
                from training.domain_pauses import compact

                y = compact(torch.from_numpy(y)).numpy()
            inputs = dec.features(torch.from_numpy(x)).numpy()
            # Calibrate only features identified by the particular subtask.
            indices = (
                list(range(7))
                if code in [0, 58, 59]
                else (
                    [0, 1, 2, 3, *range(7, 18)]
                    if code <= 3
                    else ([0, 1, 7, 10] if code < 22 else [0, 1])
                )
            )
            blocks = (y.shape[1] + BLOCK - 1) // BLOCK
            label = np.pad(
                y, ((0, 0), (0, blocks * BLOCK - y.shape[1]), (0, 0)), mode="edge"
            )
            coef = np.zeros((18, blocks * BLOCK * 6))
            coef[indices] = np.linalg.lstsq(
                inputs[:, indices], label.reshape(len(x), -1), rcond=1e-8
            )[0]
            err = abs(inputs @ coef - label.reshape(len(x), -1))
            if code <= 4 or code in [22, 58]:
                print("BC", code, np.percentile(err, [99, 100]))
            keys.extend((code, j) for j in range(blocks))
            coeffs.extend(coef.T.reshape(blocks, -1))
    finally:
        sim.close()
    code, time = torch.tensor(keys).T
    beta = torch.tensor(np.array(coeffs), dtype=torch.float32)
    head = nn.Linear(64, BLOCK * 6)
    opt = torch.optim.AdamW(
        [
            *dec.transformer.parameters(),
            *dec.time.parameters(),
            *dec.mode.parameters(),
            dec.memory,
            *head.parameters(),
        ],
        lr=0.003,
    )
    for it in range(80):
        j = torch.randint(len(code), (96,))
        z = dec.decode(code[j], time[j])
        loss = F.smooth_l1_loss(
            head(z), beta[j].reshape(len(j), -1, 18)[:, :, 0], beta=0.1
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        phi = dec.project(dec.decode(code, time)).double().numpy()
        w = np.linalg.lstsq(phi, beta.numpy().astype("d"), rcond=1e-8)[0]
        dec.control.weight.copy_(torch.from_numpy(w.T))
        print(
            "decoder deviation",
            float((dec.control(torch.tensor(phi).float()) - beta).abs().max()),
        )
    if not shorten:
        torch.save(m.state_dict(), "checkpoints/pixel-base.pt")


if __name__ == "__main__":
    torch.manual_seed(55987)
    m = PixelACT()
    m.attention.load_state_dict(
        torch.load("checkpoints/pixel-eyes.pt", weights_only=True)
    )
    m.grasp.load_state_dict(torch.load("checkpoints/pixel-grasp.pt", weights_only=True))
    train(m)
