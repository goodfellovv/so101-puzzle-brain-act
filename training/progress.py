"""Measure physical skill progress and simulate a dropped packet as a negative pair."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.hand import HandEncoder, hand_pixels
from brain_act.hierarchy import load
from brain_act.progress import changes, progress_net, snapshot, windows
from brain_act.router import Observation
from task import COMMANDS, layout
from training.rollin import Sim, diagnostics, step
from training.train_brain import token


def observe(s, command):
    frames = s.frames()
    return Observation(
        command, frames["top"], frames["wrist"], s.data.qpos[s._joint_qpos].copy()
    )


def collect():
    actor = load("checkpoints/H15.pt")
    enc = HandEncoder()
    enc.load_state_dict(torch.load("checkpoints/V01.pt", weights_only=True))
    s = Sim(light_render=True)
    records = []
    views = []
    labels = []
    cases = []
    try:
        for i, fruit in enumerate(list(COMMANDS)[:3]):
            actor.reset()
            layout(s, 91209, i, fruit)
            ob = observe(s, COMMANDS[fruit])
            for seq in range(25):
                a = actor(ob)
                if a is None:
                    break
                if actor.decision[0] in ("turn", "place"):
                    k = token(diagnostics(s, actor.cell)[2].astype(int))
                    x = hand_pixels(ob.wrist)
                    pred = int(enc(x[None]).argmax())
                    print(i, seq, actor.decision, k, pred, k == pred)
                    views.append(x.numpy())
                    labels.append(k)
                    cases.append(i)
                for w in windows(a):
                    start = snapshot(ob)
                    step(s, w)
                    ob = observe(s, COMMANDS[fruit])
                    records.append(
                        (
                            i,
                            changes(start, snapshot(ob), w[-1]).numpy(),
                            changes(start, start, w[-1]).numpy(),
                        )
                    )
            print("layout", i, "windows", len(records))
            np.savez_compressed(
                "data/vla/progress.npz",
                pairs=[(a, b) for _, a, b in records],
                ids=[j for j, _, _ in records],
                images=views,
                labels=labels,
                cases=cases,
            )
    finally:
        s.close()


def train():
    torch.manual_seed(91209)
    f = np.load("data/vla/progress.npz")
    x = torch.tensor(f["pairs"]).flatten(0, 1)
    y = torch.arange(2).repeat(len(f["pairs"]))
    cut = int((f["ids"] < 2).sum() * 2)
    net = progress_net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for it in range(300):
        logits = net(x[:cut] + torch.randn_like(x[:cut]) * 0.006)
        opt.zero_grad()
        F.cross_entropy(logits, y[:cut]).backward()
        opt.step()
        if it % 10 == 9:
            err = net(x).argmax(1) != y
            print(
                it + 1,
                "train errors",
                int(err[:cut].sum()),
                "held-out continue / repeat errors",
                err[cut:].view(-1, 2).sum(0).tolist(),
                "of",
                (len(x) - cut) // 2,
            )
            if not err.any():
                break
    torch.save(net.state_dict(), "checkpoints/C01.pt")


if __name__ == "__main__":
    collect()
    train()
