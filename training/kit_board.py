"""Visual error examples. No scoring measurements enter the deployed network."""

import argparse
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.floating import load
from library_scene import ROOT, LibrarySim
from pixel_layout import set_cubes
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from training.kit_data import BASE, OUT, frame, prepare


@torch.inference_mode()
def collect(b, *, dogs=False):
    if dogs:
        from trio_scene import TrioSim

        s = TrioSim()
    else:
        s = LibrarySim()
    s.reset("scatter_0")
    rig = RandomMount(s)
    images, targets = [], []
    try:
        split = 384 if dogs else 768
        for i in range(split + 192):
            seed = (452814 if i < split else 671385) + 10_000_000 * int(dogs)
            rng = np.random.default_rng([seed, i])
            label = (12 + i % 6) if dogs else i % 12
            kit, face = divmod(label, 6)
            ids = np.arange(4) + 4 * kit
            site = rng.uniform([0.188, -0.09], [0.245, 0.09])
            faces = np.full(4, face)
            state = rng.choice(7, 4, p=[0.40, 0.13, 0.12, 0.1, 0.1, 0.08, 0.07])
            if i < (48 if dogs else 96):
                state[:] = 0
            radii = rng.uniform(0, 0.00115, 4)
            angle = rng.uniform(-np.pi, np.pi, 4)
            yaw = rng.uniform(-0.041, 0.041, 4)
            if i < (48 if dogs else 96):
                yaw *= 0.04
                radii *= 0.04
            radii[state == 1] = rng.uniform(0.00205, 0.006, (state == 1).sum())
            yaw[state == 2] = rng.choice([-1, 1], (state == 2).sum()) * rng.uniform(
                0.105, 1.3, (state == 2).sum()
            )
            faces[state == 3] = (face + rng.integers(1, 6, (state == 3).sum())) % 6
            ids[state == 5] = (ids[state == 5] + 4) % 8
            if dogs:
                ids[state == 5] = rng.integers(8, size=(state == 5).sum())
            ids[state == 6] = (
                kit * 4 + (ids[state == 6] + rng.integers(1, 4, (state == 6).sum())) % 4
            )
            p = (
                site
                + np.asarray(CELL_CENTERS)
                + radii[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
            )
            p[state == 4] = [0.45, 0.32]
            perm = rng.permutation(4)
            s.bind(ids[perm])
            set_cubes(s, p[perm], faces[perm], yaw[perm])
            for name in CUBES:
                s.data.joint(name + "_free").qpos[2] = 0.01994
            rig.vary(seed, i, shifted=True, train=i < split)
            rgb = frame(s, "top")
            grid, white, _ = b.adapt.grid(rgb, b.adapt.initial())
            window = b.board.window(torch.tensor(site).float()[None]).unflatten(
                1, (96, 24, 2)
            )
            points = F.grid_sample(
                grid.permute(0, 3, 1, 2), window, align_corners=False
            )
            image = b.adapt.sample(rgb, points.permute(0, 2, 3, 1), white)
            images.append(image[0].unflatten(1, (4, 24)).transpose(0, 1))
            targets.append(state)
            if (i + 1) % 120 == 0:
                print(i + 1, flush=True)
    finally:
        s.close()
    return torch.stack(images), torch.tensor(np.array(targets))


def main(refine=False):
    prepare()
    torch.manual_seed(485760)
    b = load(BASE).brain
    path = ROOT / "board.pt"
    if not path.exists():
        torch.save(collect(b), path)
    cells, states = torch.load(path, weights_only=True)
    labels = torch.arange(len(cells)) % 12
    ref = cells[:96].reshape(8, 12, 4, 3, 24, 24).mean(0)
    pairs = torch.stack([cells, ref[labels]], 2).flatten(0, 1)
    state = states.flatten()
    split = 768 * 4
    m = b.board
    opt = torch.optim.AdamW(m.verify.parameters(), lr=0.00045)
    best = -1

    @torch.no_grad()
    def check(i):
        s = state[split:]
        score = torch.cat([m.compare(x) for x in pairs[split:].split(64)]).sigmoid()
        rates = [
            round(float((score[s == k] > 0.5).float().mean()), 4) for k in range(7)
        ]
        true = rates[0]
        bad = float((score[s >= 3] > 0.5).float().mean())
        print(
            "update",
            i,
            "accept rate correct/translation/yaw/face/empty/set/slot",
            rates,
            flush=True,
        )
        if refine:
            return true - 2 * bad - 0.55 * rates[1] - 0.12 * rates[
                2
            ], true >= 0.96 and rates[1] <= 0.25 and bad <= 0.01
        return true - 2 * bad - 0.12 * rates[1] - 0.05 * rates[
            2
        ], true >= 0.94 and bad <= 0.01

    last = 0
    for i in range(501 if refine else 601):
        if i % 50 == 0:
            metric, done = check(i)
            if metric > best or done:
                last = i
                best = metric
                torch.save(
                    (ref.transpose(0, 1), deepcopy(m.verify.state_dict())),
                    OUT / ("precise.pt" if refine else "board.pt"),
                )
            if done or i - last >= 150:
                return
        idx = torch.randint(split, (64,))
        pred = m.compare(pairs[idx])
        loss = F.binary_cross_entropy_with_logits(pred, (state[idx] == 0).float())
        opt.zero_grad()
        loss.backward()
        opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refine", action="store_true")
    main(p.parse_args().refine)
