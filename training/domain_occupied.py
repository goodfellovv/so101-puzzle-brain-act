"""Relearn board occupancy from partial fruit assemblies with randomized lighting."""

import argparse

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.mount import balance, correct, features, rectify
from brain_act.transfer import load
from sim import CUBES, Sim
from task import COMMANDS, GOALS, cell_xy, prepare_cube
from transfer_layout import configure


@torch.inference_mode()
def collect():
    actor = load("checkpoints/S15.pt")
    rng = np.random.default_rng(1170189)
    rows, labels = [], []
    for full in [False, True]:
        s = Sim(light_render=not full)
        try:
            for i in range(60):
                idx = i * 2 + int(full)
                fruit = list(COMMANDS)[(idx // 2 + 3 * int(full)) % 6]
                s.reset("scatter_0", goal=GOALS[fruit])
                configure(s, 1170190, idx)
                s.data.qpos[:6] = actor.entry.center.numpy()
                s.data.ctrl[s._actuators] = s.data.qpos[:6]
                flags = rng.integers(2, size=4)
                away = [[0.128, 0.112], [0.128, -0.112], [0.27, 0.113], [0.27, -0.113]]
                for j, name in enumerate(CUBES):
                    joint = s.data.joint(name + "_free")
                    xy = cell_xy(s, j) if flags[j] else np.array(away[j])
                    joint.qpos[:2] = xy + rng.uniform(-0.00045, 0.00045, 2)
                    joint.qpos[3:] = [1, 0, 0, 0]
                    joint.qvel[:] = 0
                mujoco.mj_forward(s.model, s.data)
                for j, (cube, face, yaw) in enumerate(GOALS[fruit]):
                    assert cube == j
                    if not prepare_cube(s, s.data.body(CUBES[j]), face, yaw):
                        raise RuntimeError(f"Unsettled training cube {idx} {j}")
                rgb = s.frames(["top"])["top"]
                view = correct(rgb, balance(rgb))
                shift = actor.entry.mount(
                    torch.as_tensor(features(view), dtype=torch.float64)
                ).numpy()
                image = rectify(view, shift, actor.eyes.scale.numpy(), True)
                rows.append(actor.eyes.cells(image).numpy())
                labels.append(flags)
        finally:
            s.close()
    # Report the last twelve layouts of each rendering type separately from fitting.
    held_out = np.tile(np.arange(60) >= 48, 2)
    np.savez_compressed(
        "data/transfer/occupied.npz", features=rows, labels=labels, held_out=held_out
    )


def train(source):
    torch.manual_seed(1170191)
    data = np.load("data/transfer/occupied.npz")
    test = torch.from_numpy(data["held_out"])
    x = torch.from_numpy(data["features"]).float()
    y = torch.from_numpy(data["labels"]).long()
    bundle = torch.load(f"checkpoints/{source}.pt", mmap=True, weights_only=True)
    state = bundle["model"]
    net = torch.nn.Sequential(
        torch.nn.Linear(108, 32), torch.nn.GELU(), torch.nn.Linear(32, 2)
    )
    net.load_state_dict(
        {k[14:]: v for k, v in state.items() if k.startswith("eyes.occupied.")}
    )

    def accuracy():
        with torch.no_grad():
            return int((net(x[test]).argmax(-1) == y[test]).sum())

    before = accuracy()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for i in range(300):
        scores = net(x[~test])
        if i >= 15 and torch.equal(scores.argmax(-1), y[~test]):
            break
        opt.zero_grad()
        F.cross_entropy(scores.flatten(0, 1), y[~test].flatten()).backward()
        opt.step()
    after = accuracy()
    print("occupancy held out", before, "->", after, "/96 after", i, "updates")
    if after < 95 or after < before:
        raise ValueError("Occupancy accuracy below threshold")
    state.update({"eyes.occupied." + k: v for k, v in net.state_dict().items()})
    torch.save(bundle, "checkpoints/S17.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if not args.reuse:
        collect()
    train(args.source)
