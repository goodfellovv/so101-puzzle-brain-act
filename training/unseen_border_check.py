"""Measure edge-of-view predictions offline, before and after the ACT refinement."""

import numpy as np
import torch

from library_scene import ROOT
from reference_policy import build
from reference_setup import MANIFEST
from training.kit_data import prepare
from training.unseen_border import DEST
from training.unseen_grip_data import DATA, MODELS
from training.unseen_neighbor_check import predict
from unseen_setup import install


def actuator():
    package = torch.load(MODELS / "u43-package.pt", weights_only=True, mmap=True)
    return build(install(package, ROOT / "dogs.zip", MANIFEST)).act


def groups(dest=DEST):
    truth = torch.tensor(np.load(dest / "labels.npy"), dtype=torch.float32)
    for i in range(0, len(truth), 16):
        frames = torch.from_numpy(np.load(dest / f"views-{i:03}.npy", mmap_mode="c"))
        for j in range(0, len(frames), 2):
            yield frames[j : j + 2], truth[i + j : i + j + 2]


def score(d):
    _, dist, theta = d.unbind(-1)
    return (
        int(((dist >= 3) | (theta >= 10)).sum()),
        int((dist > 10).sum()),
        float(dist.quantile(0.95)),
    )


@torch.inference_mode()
def run():
    prepare()
    act = actuator()
    values = []
    for frames, labels in groups():
        values.append(predict(act, frames, labels))
        if not len(values) % 24:
            print(2 * len(values), "scenes", flush=True)
    d = torch.cat(values)[:, -1]
    assert len(d) == 288
    truth = torch.tensor(np.load(DEST / "labels.npy"))[:, -1]
    for name, cat in [
        ("placed", torch.arange(len(d)) % 4),
        ("kit", truth[:, 4].long() // 4),
        ("near", (truth[:, 0] < 0.04).long()),
    ]:
        for k in cat.unique():
            sub = d[cat == k]
            print(name, int(k), "n", len(sub), "miss, gross, p95", score(sub))
    hit = score(d)
    print("all", hit, "actionable", hit[0] > 15 or hit[1] > 3, flush=True)
    np.save(DATA / "u54.npy", d.numpy())


if __name__ == "__main__":
    run()
