"""Generate independent exposures for a third kit only after the K35 test."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.kit import load
from library_scene import ROOT
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_board import collect as board
from training.kit_contact import collect as held
from training.kit_data import OUT, frame, prepare
from training.trio_blind import ARCHIVE, MODEL
from trio_scene import TrioSim, mix


@torch.inference_mode()
def images(net, train):
    seed, n = (57241091, 768) if train else (51328600, 256)
    split = "train" if train else "dev"
    path = ROOT / f"trio-{split}.npy"
    raw = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(n, 2, 3, 160, 160)
    )
    poses = np.load("data/closed/attention.npy")[698 + np.array([0, 27, 54]), 7:13]
    labels = []
    s = TrioSim()
    rig = RandomMount(s)
    try:
        for i in range(n):
            rng = np.random.default_rng([seed, i, 10572])
            ids = mix(rng, 2, i % 4 + 1)
            p, face, yaw = sample(seed, i)
            s.bind(ids)
            s.reset("scatter_0")
            set_cubes(s, p, face, yaw)
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            rig.vary(seed, i, shifted=True, train=train)
            top = frame(s, "top")
            b = net.brain
            grid, color, _ = b.adapt.grid(top, b.adapt.initial())
            clean = b.adapt.sample(top, grid, color)
            top_view = b.view.fuse(clean[:, None].expand(-1, 2, -1, -1, -1))
            wrist = []
            for q in poses:
                s.data.qpos[:6] = q
                mujoco.mj_forward(s.model, s.data)
                wrist.append(frame(s, "wrist"))
            a = net.act
            grid, color, _ = a.adapt.grid(wrist[0], a.adapt.initial())
            pair = torch.stack([a.adapt.sample(v, grid, color) for v in wrist[1:]], 1)
            hand = a.attention.fuse(pair)
            raw[i] = (
                (torch.cat([top_view, hand]) * 255).round().clamp(0, 255).byte().numpy()
            )
            labels.append(np.column_stack([p, face, yaw, ids, np.zeros(4)]))
            if (i + 1) % 128 == 0:
                raw.flush()
                np.save(ROOT / f"trio-{split}-labels.npy", labels)
                print("views", seed, i + 1, flush=True)
    finally:
        s.close()


def main(command):
    prepare()
    recorded = json.loads(
        Path("experiments/library/results/k35-blind.json").read_text()
    )
    if (
        recorded["model"] != MODEL
        or recorded["archive"] != ARCHIVE
        or len(recorded["rows"]) != 160
    ):
        raise ValueError("Missing complete transfer baseline")
    net = load(OUT / "k30.pt")
    if command == "images":
        images(net, False)
        images(net, True)
    elif command == "held":
        for test in (False, True):
            torch.save(
                held(net.act, test, dogs=True), ROOT / f"dogs-held-{int(test)}.pt"
            )
    else:
        torch.save(board(net.brain, dogs=True), ROOT / "dogs-board.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["images", "held", "board"])
    main(cli.parse_args().command)
