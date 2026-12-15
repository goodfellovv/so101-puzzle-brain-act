"""Offline-only generation and supervised distillation of high-level decisions."""

import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from expert.expert import set_state
from sim import FACE_NORMALS, FACE_RIGHT, Sim
from task import COMMANDS, GOALS, cell_xy
from training.fit_motors import joint_labels

Z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
# Relative rotations measured from the three regrasp families in the archive.
TRANSFORMS = np.array(
    [
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
        [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    ]
)
BASES = np.stack(
    [FACE_RIGHT, np.cross(FACE_NORMALS, FACE_RIGHT), FACE_NORMALS], axis=-1
).astype(int)
ALL = [np.linalg.matrix_power(Z, i) @ b.T for b in BASES for i in range(4)]
IDS = {a.tobytes(): j for j, a in enumerate(ALL)}


def token(a):
    return IDS[np.ascontiguousarray(a, dtype=int).tobytes()]


def oh(n, index):
    return np.eye(n, dtype="f")[index]


def classify(w, name, features, labels, width, limit=800):
    x = torch.tensor(np.array(features), dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    model = nn.Sequential(
        nn.Linear(x.shape[1], width), nn.ReLU(), nn.Linear(width, int(y.max()) + 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025)
    for i in range(limit):
        outputs = model(x)
        if i % 10 == 0 and torch.equal(outputs.argmax(1), y):
            print(name, len(x), "correct at", i)
            break
        loss = F.cross_entropy(outputs, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    else:
        raise ValueError(f"{name} failed to learn switches")
    for j, p in enumerate(model.parameters()):
        w[f"{name}{j}"] = p.detach().numpy()


def teach_command(w):
    # Train a categorical encoder with fully crossed visual and language factors.
    x = []
    y = []
    for cmd, f, q, h in itertools.product(range(6), range(6), range(4), range(2)):
        target = GOALS[list(COMMANDS)[cmd]][0][1]
        r = np.linalg.matrix_power(Z, q + h) @ BASES[f].T @ BASES[target]
        x.append(np.r_[oh(6, cmd), oh(6, f), oh(4, q), oh(2, h)])
        y.append(token(r))
    classify(w, "intent", x, y, 192)
    w["commands"] = np.array(list(COMMANDS.values()))


def teach_switch(w):
    # Contact failure, task progress and STOP are supervised outcomes.
    rng = np.random.default_rng(81567)
    xs = []
    ys = []
    for flags in itertools.product(range(2), repeat=4):
        for i in range(60):
            q = w["home"] + rng.normal(0, 0.01, 6)
            obs = np.where(flags, rng.uniform(0.78, 1, 4), rng.uniform(0, 0.2, 4))
            xs.append(np.r_[q, obs])
            ys.append(next((i for i, f in enumerate(flags) if not f), 6))
    for i in range(1024):
        q = rng.normal(0, 0.13, 6)
        q[:4] += [0, -0.27, 0.30, 1.55]
        q[4] = rng.uniform(-2.8, 2.8)
        q[-1] = rng.uniform(0.26, 0.34) if i % 2 else rng.uniform(-0.17, 0.08)
        xs.append(np.r_[q, rng.uniform(0, 1, 4)])
        ys.append(4 if i % 2 else 5)
    classify(w, "gate", xs, ys, 48)


def teach_manipulation(w):
    # Value iteration on training-time empirical skill outcomes only. Do not
    # export transitions, trajectories or the demonstrator to the actor.
    nxt = np.array([[token(t @ r) for t in TRANSFORMS] for r in ALL])
    xs = []
    ys = []
    zs = []
    us = []
    for cell in range(4):
        costs = np.full((24, 4, 6), 100.0)
        for h in range(-1, 2):
            end = token(np.linalg.matrix_power(Z, -h))
            costs[end, :3, 4 + h] = -w["quality"][cell, :, h + 1]
        for _ in range(8):
            values = costs.min(2)
            costs[:, :, :3] = (values[nxt, np.arange(3)] + 1.0)[:, None, :]
        for k, last in itertools.product(range(24), range(4)):
            xs.append(np.r_[oh(4, cell), oh(24, k), oh(4, last)])
            ys.append(int(np.argmin(costs[k, last])))
        print("cell", cell, "max cost", costs[:, 3].min(1).max())
    for k, j in itertools.product(range(24), range(3)):
        zs.append(np.r_[oh(24, k), oh(3, j)])
        us.append(nxt[k, j])
    classify(w, "motor", xs, ys, 96)
    classify(w, "memory", zs, us, 96)


def fit_recovery(w):
    s = Sim(render=False)
    s.reset("scatter_0")
    w["home"] = s.data.ctrl.copy()
    w["cells"] = np.array([cell_xy(s, j) for j in range(4)])
    x = []
    y = []
    for part in (0, 8):
        for state in np.load(f"data/D04{part}.npz")["states"]:
            set_state(s, state)
            start = s.data.qpos[:6].copy()
            start[5] = 0.5
            x.append(np.r_[1, start[:5]])
            y.append(joint_labels(start, (w["home"], 40), (w["home"], 12)))
    w["recover"] = np.linalg.lstsq(x, np.reshape(y, (len(x), -1)), rcond=1e-4)[
        0
    ].reshape(6, 52, 6)
    s.close()


def train(dest, screen=False, shorten=False):
    torch.manual_seed(444)
    w = dict(np.load("checkpoints/P06.npz"))
    w.update(dict(np.load("checkpoints/V05.npz")))
    fit_recovery(w)
    teach_command(w)
    teach_switch(w)
    if screen:
        adjust_scores(w)
    if shorten:
        compact(w)
    teach_manipulation(w)
    to_omit = {"quality", "home"}
    np.savez(dest, **{k: v for k, v in w.items() if k not in to_omit})


def adjust_scores(w):
    # Bound this screen to the prespecified first 220 training probes.
    scores = np.load("data/returns.npz")["results"][:220]
    for key in np.unique(scores[:, :3], axis=0):
        c, g, h = map(int, key)
        observations = scores[(scores[:, :3] == key).all(1)]
        risk = 1 - observations[:, 3].mean()
        w["quality"][c, g + 1, h + 1] -= 10 * risk
    return w


def compact(w):
    from training.train_turn import resize

    w["pick"] = w["pick"][:, :, :145]
    for key in list(w):
        a = w[key]
        if key.startswith("release"):
            w[key] = np.concatenate(
                [a[:, :122], resize(a[:, 122:158], 26), a[:, 158:166]], axis=1
            )
        if key.startswith("flip"):
            w[key] = np.concatenate([resize(a[:, :26], 22), a[:, 26:-5]], axis=1)
    return w


if __name__ == "__main__":
    import sys

    variant = sys.argv[1] if len(sys.argv) > 1 else "R08"
    if variant not in ("R08", "S09", "T10"):
        raise ValueError(variant)
    train(
        Path("checkpoints") / (variant + ".npz"),
        screen=variant != "R08",
        shorten=variant == "T10",
    )
