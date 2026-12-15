"""Supervised task grounding and recurrent distillation on training combinations."""

import itertools

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.executive import Executive, text_vector
from brain_act.policy import classify, onehot
from sim import Sim
from task import COMMANDS


def teach(module, x, y, rate, name):
    opt = torch.optim.AdamW(module.parameters(), lr=rate)
    for step in range(360):
        logits = module(*x)
        hits = int((logits.argmax(1) == y).sum())
        if step % 20 == 0 or hits == len(y):
            print(name, step, hits, "/", len(y))
        if hits == len(y):
            return
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise ValueError(name)


def switches(brain):
    rng = np.random.default_rng(86402)
    s = Sim(render=False)
    s.reset("scatter_0")
    home = s.data.ctrl.copy()
    s.close()
    samples = []
    labels = []
    for flags in itertools.product(range(2), repeat=4):
        for _ in range(32):
            samples.append(np.r_[home + rng.normal(0, 0.038, 6), flags])
            labels.append(next((i for i, f in enumerate(flags) if not f), 6))
    for i in range(768):
        q = rng.normal(0, 0.13, 6)
        q[:4] += [0, -0.27, 0.30, 1.55]
        q[4] = rng.uniform(-2.8, 2.8)
        q[5] = rng.uniform(0.26, 0.34) if i % 2 else rng.uniform(-0.17, 0.08)
        samples.append(np.r_[q, rng.integers(2, size=4)])
        labels.append(4 if i % 2 else 5)
    x = torch.tensor(np.array(samples), dtype=torch.float32)
    y = torch.tensor(labels)
    teach(brain.gate, [x], y, 0.02, "gate")
    pairs = torch.cartesian_prod(torch.arange(4), torch.arange(4))
    teach(
        brain.match,
        [F.one_hot(pairs, 4).flatten(1).float()],
        (pairs[:, 0] == pairs[:, 1]).long(),
        0.025,
        "match",
    )
    return x, y


def ground(model, w):
    samples = torch.cartesian_prod(torch.arange(6), torch.arange(24), torch.arange(16))
    tokens, vis, regions = samples.T
    lang = torch.stack([text_vector(s) for s in COMMANDS.values()])[tokens]
    labels = []
    for cmd, v, m in samples.tolist():
        features = np.r_[
            onehot(6, cmd),
            onehot(6, v // 4),
            onehot(4, v % 4),
            onehot(2, -w["heads"][m]),
        ]
        labels.append(classify(w, "intent", features))
    target = torch.tensor(labels)
    teach(model, [lang, vis, regions], target, 0.003, "ground")
    return samples, target


def teach_gru(net, w):
    labels = torch.full((96, 5), -100)
    for index in range(96):
        cell, state = divmod(index, 24)
        last = 3
        for j in range(5):
            mode = classify(
                w, "motor", np.r_[onehot(4, cell), onehot(24, state), onehot(4, last)]
            )
            labels[index, j] = mode
            if mode >= 3:
                break
            state = classify(w, "memory", np.r_[onehot(24, state), onehot(3, mode)])
            last = mode
        else:
            raise ValueError("unfinished teacher")
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for step in range(360):
        h = net.start(torch.arange(96))
        outputs = []
        for a in labels.T:
            outputs.append(net.action(h))
            h = net.advance(h, a.clamp(0, 2))
        pred = torch.stack(outputs, 1)
        correct = ((pred.argmax(2) == labels) | (labels == -100)).all(1).sum()
        if step % 10 == 0 or correct == 96:
            print("recurrent", step, int(correct), "/96")
        if correct == 96:
            with torch.no_grad():
                for j, chain in enumerate(labels):
                    h = net.start(torch.tensor([j]))
                    for a in chain:
                        result = net.action(h).argmax(1)
                        assert int(result) == int(a)
                        if int(result) >= 3:
                            break
                        h = net.advance(h, result)
            return labels
        loss = F.cross_entropy(pred.flatten(0, 1), labels.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise ValueError("recurrent")


if __name__ == "__main__":
    torch.manual_seed(86127)
    brain = Executive()
    w = dict(np.load("checkpoints/T10.npz"))
    x, y = switches(brain)
    chains = teach_gru(brain.sequence, w)
    samples, target = ground(brain.ground, w)
    torch.save(brain.state_dict(), "checkpoints/H13.pt")
    np.savez_compressed(
        "data/hierarchy/brain.npz",
        switch=x.numpy(),
        action=y.numpy(),
        sequences=chains.numpy(),
        ground=samples.numpy(),
        target=target.numpy(),
        commands=np.array(list(COMMANDS.values())),
    )
