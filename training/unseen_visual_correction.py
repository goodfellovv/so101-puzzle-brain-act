"""U247–248. Wrist-only detection of an otherwise correct square needing a nudge."""

import argparse

import mujoco
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from pixel_layout import set_cubes
from reference_policy import build
from sim import CELL_CENTERS, CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_projection import by_command, rows
from training.trio_sources import TrainingSim
from training.unseen_coherence import reference
from training.unseen_disappearance import painter
from training.unseen_disengagement import net_state
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from training.unseen_two_sides import example

PATH = MODELS / "u247.pt"
GRID = DATA / "u247-window.pt"
GROUPS = {
    "train": (41829764, 16, 136485),
    "dev": (73294128, 8, 157441),
    "test": (59487136, 12, 148916),
}
SIZE = 48


class SquareEvidence(nn.Module):
    """Attention over local visual matches without a coordinate or angle readout."""

    def __init__(self):
        super().__init__()
        self.window = nn.Linear(2, 4 * 28 * 28 * 2)
        self.token = nn.Sequential(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU()
        )
        self.output = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 2))

    def patches(self, view, site):
        grid = self.window(site).view(-1, 4 * 28, 28, 2)
        glimpse = F.grid_sample(view, grid, align_corners=False)
        return glimpse.unflatten(2, (4, 28)).transpose(1, 2)

    @staticmethod
    def signals(views, reference):
        a, b = views.flatten(0, 1), reference.flatten(0, 1)
        local = F.unfold(a, 16).reshape(len(a), 3, 256, 169)
        ref = b[:, :, 4:-4, 4:-4].reshape(len(a), 3, 256, 1)
        left = local - local.mean(2, keepdim=True)
        right = ref - ref.mean(2, keepdim=True)
        colour = (local.mean(2) - ref.mean(2)).abs()

        def affinity(x, y):
            return F.cosine_similarity(
                x.flatten(1, 2), y.flatten(1, 2), dim=1, eps=0.005
            )

        similarity = affinity(left, right)
        contrast = affinity(local - 0.5, ref - 0.5)
        loss = (local - ref).abs().mean((1, 2))
        return (
            torch.cat([colour, torch.stack([similarity, contrast, loss], 1)], 1)
            .transpose(1, 2)
            .unflatten(0, (-1, 4))
        )

    def decide(self, features, piece):
        tokens = self.token(features).amax(2)
        chosen = (piece[:, None] @ tokens).squeeze(1)
        return self.output(torch.cat([chosen, tokens.mean(1), tokens.amin(1)], 1))

    def forward(self, view, site, reference, piece):
        return self.decide(self.signals(self.patches(view, site), reference), piece)


def calibration():
    # Offline fit of the spatial transformer to the ACT wrist feature plane.
    sites = np.random.default_rng(692713).uniform(
        [0.188, -0.086], [0.220, 0.086], (64, 2)
    )
    t = (np.arange(28) + 0.5 - 14) * 0.002
    mesh = np.stack(np.meshgrid(t, -t), -1)
    xy = (
        sites[:, None, None, None, :]
        + np.asarray(CELL_CENTERS)[:, None, None, :]
        + mesh
    )
    grids = ((xy - [0.02, -0.16]) / 0.002 - 79.5) / 80
    w = np.linalg.lstsq(
        np.c_[sites, np.ones(len(sites))], grids.reshape(len(sites), -1), rcond=None
    )[0]
    return {
        "weight": torch.tensor(w[:2].T, dtype=torch.float32),
        "bias": torch.tensor(w[2], dtype=torch.float32),
    }


def situation(seed, i):
    g, k = divmod(i, 6)
    c, site, p, f, yaw = example(seed, 4 * i + g % 4)
    faces = np.full(4, f)
    ids = np.arange(4)
    rng = np.random.default_rng([seed, i, 647])
    if k == 2:
        p[c] += np.sign(CELL_CENTERS[c]) * rng.uniform(0.013, 0.029, 2)
    if k == 3:
        yaw[c] += int(rng.integers(1, 4)) * np.pi / 2
    if k == 4:
        faces[c] = (f + int(rng.integers(1, 6))) % 6
    if k == 5:
        j = (c + int(rng.integers(1, 4))) % 4
        if g % 3 == 0:
            p[j] += np.sign(CELL_CENTERS[j]) * rng.uniform(0.014, 0.028, 2)
        else:
            ids[c], ids[j] = ids[j], ids[c]
    return ids, site, p, faces, yaw, f, c, k


def observe(env, rig, poses, seed, i):
    ids, site, p, faces, yaw, f, c, k = situation(seed, i)
    env.bind(ids)
    env.reset("scatter_0")
    rig.vary(seed, i, shifted=True)
    set_cubes(env, p, faces, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    frames = []
    for q in poses:
        env.data.qpos[:6] = q
        mujoco.mj_forward(env.model, env.data)
        frames.append(env.frames(["wrist"])["wrist"].copy())
    return np.stack(frames), site, f, c, k


def file(split, g):
    return DATA / f"u247-{split}-{g:02}.pt"


@torch.inference_mode()
def extract(split):
    seed, n, first = GROUPS[split]
    if split == "train" and not GRID.exists():
        torch.save(calibration(), GRID)
    window = SquareEvidence()
    window.window.load_state_dict(read(GRID))
    a = build(net_state(first, "u205-package")).act
    projection = read(MODELS / "u205-package.pt")["projections"][2]
    poses = np.load("data/closed/attention.npy", mmap_mode="r")[
        698 + np.array([0, 27, 54]), 7:13
    ]
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        for g in range(n):
            target = file(split, g)
            if target.exists():
                continue
            art = first + g
            substitute(env, 0, art, painter)
            templates = by_command(F.linear(rows(reference(art, painter)), projection))
            signals, labels = [], []
            for i in range(SIZE):
                views, site, f, c, k = observe(env, rig, poses, seed, g * SIZE + i)
                home, early, late = (
                    torch.from_numpy(views)
                    .float()
                    .permute(0, 3, 1, 2)
                    .unsqueeze(1)
                    .div(255)
                )
                grid, colour, _ = a.adapt.grid(home, a.adapt.initial())
                pair = torch.stack(
                    [a.adapt.sample(v, grid, colour) for v in (early, late)], 1
                )
                view = a.attention.fuse(pair)
                crop = window.patches(view, torch.tensor(site).float()[None])
                x = window.signals(crop, templates[f : f + 1])
                assert x.shape == (1, 4, 169, 6) and x.isfinite().all()
                signals.append(x)
                labels.append([c, k])
            torch.save((torch.cat(signals), torch.tensor(labels)), target)
            print(split, g + 1, checksum(target), flush=True)
    finally:
        env.close()


def data(split):
    values = [read(file(split, j)) for j in range(GROUPS[split][1])]
    features, ids = (torch.cat(list(t)) for t in zip(*values, strict=True))
    return features, torch.eye(4)[ids[:, 0]], ids[:, 1]


@torch.no_grad()
def score(net, ds):
    x, p, k = ds
    hits = torch.cat(
        [
            net.decide(t, c).argmax(-1) == 1
            for t, c in zip(x.split(32), p.split(32), strict=True)
        ]
    )
    return [int(hits[k == i].sum()) for i in range(6)]


def train():
    assert not PATH.exists()
    torch.manual_seed(218391)
    net = SquareEvidence()
    net.window.load_state_dict(read(GRID))
    x, p, k = data("train")
    dev = data("dev")
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best, last = 10**6, 0
    for step in range(1, 501):
        idx = torch.randint(len(k), (48,))
        logits = net.decide(x[idx], p[idx])
        loss = F.cross_entropy(
            logits, (k[idx] < 2).long(), weight=torch.tensor([2.0, 1.0])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25:
            continue
        scores = score(net, dev)
        correct, bad = sum(scores[:2]), sum(scores[2:])
        print(step, scores, correct, bad, flush=True)
        if correct >= 100 and bad <= 2:
            torch.save(net.state_dict(), PATH)
            print("model", checksum(PATH), "passed True", flush=True)
            return
        penalty = 128 - correct + 6 * bad
        if penalty < best:
            best, last = penalty, step
        if step - last >= 150:
            break
    print("passed False", flush=True)


def validate():
    extract("test")
    net = SquareEvidence().eval()
    net.load_state_dict(read(PATH))
    scores = score(net, data("test"))
    correct, bad = sum(scores[:2]), sum(scores[2:])
    print(scores, correct, bad, "passed", correct >= 150 and bad <= 3, flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["extract", "train", "test"])
    task = p.parse_args().task
    if task == "extract":
        extract("train")
        extract("dev")
    elif task == "train":
        train()
    else:
        validate()
