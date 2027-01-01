"""Common-camera features for training a judge on small rotations."""

import argparse
from pathlib import Path

import numpy as np

from sim import CELL_CENTERS
from training.unseen_terminal_scene import render, scene

VIEWS = Path("outputs/unseen/cells68")
SEED = 96304172
PRINT = 936721
COUNT = 12
LIMITS = (2, 5, 9)


def labels(i, seed=SEED, limits=LIMITS):
    site, face, label, order, points, faces, yaw = scene(i, seed, limits)
    error = np.linalg.norm(points - site - np.array(CELL_CENTERS), axis=1)
    target = np.zeros(4, dtype=np.int64)
    target[error > 0.002] = 1
    target[np.abs(yaw) > np.deg2rad(5)] = 2
    target[face != faces] = 3
    assert target.sum() == label and target.max() == label
    return site, face, order, target


def build(dest=VIEWS, seed=SEED, base=PRINT, count=COUNT, limits=LIMITS, name="u68"):
    import torch

    from evaluate import checksum
    from reference_policy import load
    from training.kit_data import prepare
    from training.trio_cells import references
    from training.trio_sources import printed
    from training.unseen_grip_data import DATA, MODELS
    from training.unseen_terminal_check import choose, observe

    prepare()
    brain = load(MODELS / "u22.pt").brain
    dev = []
    with torch.inference_mode():
        for group in range(count):
            out = DATA / f"{name}-{group:02d}.pt"
            if not out.exists():
                refs = references(printed(base + group))
                rows = []
                for start in range(180 * group, 180 * (group + 1), 12):
                    images = torch.from_numpy(
                        np.load(dest / f"views-{start:04d}.npy", mmap_mode="c")
                    )
                    samples = [
                        labels(i, seed, limits) for i in range(start, start + 12)
                    ]
                    site, face, order, truth = [
                        torch.from_numpy(np.stack(arr))
                        for arr in zip(*samples, strict=True)
                    ]
                    features = []
                    for j in range(0, len(images), 2):
                        k = slice(j, j + 2)
                        a, b = (images[k].float().permute(0, 1, 4, 2, 3) / 255).unbind(
                            1
                        )
                        features.append(
                            observe(brain, a, b, site[k].float(), refs[face[k]])
                        )
                    rows.append((torch.cat(features), order, truth))
                data = tuple(torch.cat(t) for t in zip(*rows, strict=True))
                torch.save(data, out.with_suffix(".tmp.pt"))
                out.with_suffix(".tmp.pt").rename(out)
            x, order, truth = torch.load(out, weights_only=True)
            assert x.shape == (720, 4, 151)
            print(group, truth.sum(-1).bincount().tolist(), checksum(out), flush=True)
            if name == "u68" and group >= 8:
                evidence = brain.board.verify.classify(x).view(-1, 4).sigmoid()
                decision = choose(brain, evidence, order)
                dev.append(torch.stack([truth.sum(-1), decision], 1))
    if dev:
        truth, decision = torch.cat(dev).unbind(1)
        error = (truth == 0) != (decision == 4)
        scores = truth[error].bincount(minlength=4)
        numbers = truth.bincount()
        print(
            "dev sizes",
            numbers,
            "errors",
            scores,
            "passed",
            bool(scores[2] / numbers[2] >= 0.30),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("render", "features"))
    if p.parse_args().job == "render":
        render(VIEWS, SEED, PRINT, COUNT, LIMITS)
    else:
        build()
