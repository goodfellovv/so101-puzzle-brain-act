"""U260. Training observations from full or vacant cells, with varied print contrast."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.corrective_policy import SquareEvidence
from evaluate import checksum
from reference_policy import build
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_projection import by_command, rows
from training.trio_sources import TrainingSim
from training.unseen_coherence import reference
from training.unseen_corrective_act import WEIGHTS
from training.unseen_disappearance import painter
from training.unseen_disengagement import net_state
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from training.unseen_two_sides import example
from training.unseen_vacant import vacant
from training.unseen_visual_correction import PATH, observe

SPLIT = {
    "train": (63937821, 637891, 12),
    "dev": (9815427, 738291, 4),
    "test": (41396752, 369741, 8),
}


def pastel(seed, face, side):
    tiles = painter(seed, face, side)
    rng = np.random.default_rng([seed, face, 2738])
    amount = rng.uniform(0.22, 1, (4, 1, 1, 1))
    paper = rng.uniform(180, 250, (4, 1, 1, 3))
    return np.round(tiles * amount + paper * (1 - amount)).astype(np.uint8)


def scenes(seed, i):
    if (i // 8) % 2:
        ids, site, p, faces, yaw, f, c, _ = vacant(seed, i)
        return ids, site, p, faces, yaw, f, c, 0
    c, site, p, f, yaw = example(seed, i)
    return np.arange(4), site, p, np.full(4, f), yaw, f, c, 1


def file(split, g):
    return DATA / f"u260-{split}-{g:02}.pt"


@torch.inference_mode()
def run():
    prepare()
    assert checksum(PATH) == WEIGHTS["u247"]
    net = SquareEvidence().eval()
    net.load_state_dict(read(PATH))
    a = build(net_state(637891, "u205-package")).act
    projection = read(MODELS / "u205-package.pt")["projections"][2]
    poses = np.load("data/closed/attention.npy", mmap_mode="r")[
        698 + np.array([0, 27, 54]), 7:13
    ]
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        for group, (seed, first, n) in SPLIT.items():
            for j in range(n):
                path = file(group, j)
                if path.exists():
                    continue
                art = first + j
                substitute(env, 0, art, pastel)
                refs = by_command(F.linear(rows(reference(art, pastel)), projection))
                views, logits, truth = [], [], []
                for i in range(32):
                    images, site, f, c, k = observe(
                        env, rig, poses, seed, j * 32 + i, scenes
                    )
                    home, early, late = (
                        torch.from_numpy(images)
                        .float()
                        .permute(0, 3, 1, 2)
                        .unsqueeze(1)
                        .div(255)
                    )
                    grid, colour, _ = a.adapt.grid(home, a.adapt.initial())
                    pair = torch.stack(
                        [a.adapt.sample(v, grid, colour) for v in (early, late)], 1
                    )
                    patch = net.patches(
                        a.attention.fuse(pair), torch.tensor(site).float()[None]
                    )
                    score = net.decide(
                        net.signals(patch, refs[f : f + 1]), torch.eye(4)[c : c + 1]
                    )
                    views.append(patch[:, c])
                    logits.append(score)
                    truth.append(k)
                torch.save(
                    (torch.cat(views), torch.cat(logits), torch.tensor(truth)), path
                )
                print(group, j, checksum(path), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    run()
