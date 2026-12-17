"""Refit the pick ACT readout with an elevated far transfer. Training only."""

import argparse

import numpy as np
import torch

from brain_act.skill_act import BLOCK, SkillACT
from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.fit_motors import joint_labels


def labels():
    data = np.load("data/vla3/pick3.npz")
    s = Sim(render=False)
    s.reset("scatter_0")
    teacher = AssemblyExpert(s, Goal(0, 0, 0, 0))
    y = data["y"]
    try:
        for i, ((r, _, b), a) in enumerate(zip(data["x"], y, strict=True)):
            up = teacher.ik(
                np.r_[teacher.pivot + [0.205, 0.0], 0.095],
                None,
                a[90, -1],
                pitch=np.pi / 2 - 0.16,
                roll=a[90, 4],
            )
            if up is None:
                raise ValueError(f"No label {i}: {r}, {b}")
            a[91:112] = joint_labels(a[90], (up, 10), (a[111], 11))
    finally:
        s.close()
    print("raised far examples", len(y))
    np.savez_compressed("data/transfer/carry.npz", x=data["x"], y=y)
    return data["x"], y - data["y"]


@torch.inference_mode()
def train(source):
    fit_labels(source, "S06", *labels())


@torch.inference_mode()
def fit_labels(source, destination, x, delta):
    bundle = torch.load(f"checkpoints/{source}.pt", weights_only=True, mmap=True)
    state = bundle["model"]
    net = SkillACT(0).double().eval()
    net.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("pick.")})
    center, width = state["reach.normalization"][2].numpy()
    x[:, 0] = (x[:, 0] - center) / width
    x[:, 1] = np.random.default_rng(900201).uniform(-1.1, 1.1, len(x))
    v = net.sense(torch.as_tensor(np.pad(x, ((0, 0), (0, 2)))))
    goals = torch.tensor([[0], [1], [2], [16]])
    z = net.decode(goals).flatten(0, 1)
    target = np.pad(delta, ((0, 0), (0, net.steps * BLOCK - net.length), (0, 0)))
    y = torch.from_numpy(target).reshape(len(x), net.steps, -1).permute(1, 2, 0)
    beta = y @ torch.linalg.pinv(v, rtol=1e-9).T
    fit = torch.linalg.pinv(z, rtol=1e-12)[
        :, net.steps * 2 : net.steps * 3
    ] @ beta.flatten(1)
    w = net.control.weight
    update = fit.reshape(w.shape[1], w.shape[0], w.shape[2]).transpose(0, 1)
    state["pick.control.weight"] = (w + update).contiguous()
    err = (beta @ v.T - y).abs().flatten().numpy()
    print("readout residual p99/max", np.percentile(err, [99, 100]))
    torch.save(bundle, f"checkpoints/{destination}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    train(p.parse_args().source)
