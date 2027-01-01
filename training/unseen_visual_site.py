"""Measure selected sites from original held-out image tensors and predicted identities."""

import numpy as np
import torch

from brain_act.kit import Destination
from reference_policy import load
from training.kit_data import prepare
from training.unseen_destination import metrics, results
from training.unseen_grip_data import MODELS
from training.unseen_overlap import DEST
from training.unseen_pairs import ROOT, read


def corpus():
    for g in range(4):
        yield read(ROOT / f"k54-1-{g}.pt")
    x = torch.from_numpy(np.load(ROOT / "trio-dev.npy", mmap_mode="c"))[:, 0]
    y = torch.tensor(np.load(ROOT / "trio-dev-labels.npy"), dtype=torch.float32)
    yield x, y, read("checkpoints/library/k56.pt")["top"]


@torch.inference_mode()
def run():
    prepare()
    b = load(MODELS / "u20-dev.pt").brain
    new = Destination(True).eval()
    new.load_state_dict(read(DEST))
    measures = [[], []]
    for g, (frames, y, keys) in enumerate(corpus()):
        b.view.appearance.keys.copy_(keys)
        for x, t in zip(frames.split(2), y.split(2), strict=True):
            _, ix, h, identity, belief = b.view.retrieve((x.float() / 255 - 0.55) * 3)
            available = b.inventory(h, identity)[0].sigmoid()
            for k in range(1 if g < 4 else 0, 3):
                collection = torch.eye(3)[k : k + 1].expand(len(x), -1)
                args = (
                    t[:, :, :2].float(),
                    t[:, :, 4].long(),
                    ix,
                    belief,
                    available[:, k : k + 1],
                    collection,
                )
                for j, site in enumerate([b.site, new]):
                    measures[j].append(metrics(b, site, args))
        print("images", len(frames), "group", g, flush=True)
    results(measures)


if __name__ == "__main__":
    run()
