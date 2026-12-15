"""One round of learner rollout, expert relabelling and switch fine-tuning."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.hierarchy import load
from brain_act.router import Observation
from task import COMMANDS, layout
from training.rollin import Sim, diagnostics, step


def collect(actor):
    s = Sim(light_render=True)
    inputs = []
    labels = []
    try:
        for i in range(12):
            fruit = list(COMMANDS)[i % 6]
            for fault in [False, True]:
                actor.reset()
                layout(s, 86611, i, fruit)
                frames = s.frames()
                a = actor(
                    Observation(
                        COMMANDS[fruit],
                        frames["top"],
                        frames["wrist"],
                        s.data.qpos[s._joint_qpos].copy(),
                    )
                )
                if fault:
                    a[:, 5] = np.maximum(a[:, 5], 0.49)
                step(s, a)
                q = s.data.qpos[s._joint_qpos].copy()
                top = s.frames(["top"])["top"]
                with torch.no_grad():
                    flags = actor.eyes.occupied(actor.eyes.cells(top)).argmax(1)
                    x = torch.cat([torch.tensor(q, dtype=torch.float32), flags.float()])
                    predicted = int(actor.brain.gate(x).argmax())
                # The expert sees the actual contact only during DAgger.
                target = 4 if diagnostics(s, actor.cell)[3] else 5
                print(i, fault, round(q[5], 4), predicted, target)
                inputs.append(x.numpy())
                labels.append(target)
    finally:
        s.close()
    np.savez("data/hierarchy/retries.npz", switch=inputs, action=labels)


def train(actor):
    initial = np.load("data/hierarchy/brain.npz")
    labeled = np.load("data/hierarchy/retries.npz")
    rng = np.random.default_rng(86613)
    # Preserve the nominal data. Teach invariance to other objects and
    # arm positions around each newly visited holding pose.
    xs = [initial["switch"], labeled["switch"]]
    ys = [initial["action"], labeled["action"]]
    for row, label in zip(labeled["switch"], labeled["action"]):
        copies = np.tile(row, (56, 1))
        copies[:, :4] += rng.normal(0, 0.09, (len(copies), 4))
        copies[:, 4] = rng.uniform(-2.8, 2.8, len(copies))
        copies[:, 5] += rng.uniform(-0.041, 0.041, len(copies))
        copies[:, 6:] = rng.integers(2, size=(len(copies), 4))
        xs.append(copies)
        ys.append(np.full(len(copies), label))
    x = torch.tensor(np.vstack(xs), dtype=torch.float32)
    y = torch.tensor(np.concatenate(ys))
    gate = actor.brain.gate.train()
    opt = torch.optim.AdamW(gate.parameters(), lr=0.019)
    for i in range(240):
        pred = gate(x)
        n = int((pred.argmax(1) != y).sum())
        if i % 10 == 0 or n == 0:
            print("switch update / wrong / total", i, n, len(x))
        if n == 0:
            torch.save(gate.state_dict(), "checkpoints/H15-gate.pt")
            torch.save(actor.state_dict(), "checkpoints/H15.pt")
            return
        opt.zero_grad()
        F.cross_entropy(pred, y).backward()
        opt.step()
    raise ValueError("incomplete coverage")


if __name__ == "__main__":
    torch.manual_seed(86611)
    actor = load("checkpoints/H14.pt")
    collect(actor)
    train(actor)
