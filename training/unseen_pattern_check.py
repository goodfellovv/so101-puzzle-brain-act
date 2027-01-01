"""Offline U59. Unseen procedural examples on the complete ACT contact attention."""

import torch

from library_scene import ROOT
from reference_policy import build
from reference_setup import MANIFEST
from training.kit_data import prepare
from training.unseen_focus import error, features, metrics, source
from training.unseen_grip_data import MODELS
from unseen_setup import install


@torch.inference_mode()
def run():
    prepare()
    package = torch.load(MODELS / "u58-package.pt", weights_only=True, mmap=True)
    act = build(install(package, ROOT / "dogs.zip", MANIFEST)).act
    scores = []
    for frame, truth in source(act, "procedural"):
        z, query, original, labels = features(act, frame, truth)
        pred = act.focus.branches(z, query, original)
        scores.append(error(pred, labels))
        if not len(scores) % 16:
            print("probed", len(scores) * 16, flush=True)
    values = torch.cat(scores)
    assert len(values) == 1024
    s = metrics(values, "K55 with U58")
    print("passed", s[0] <= 63 and s[1] <= 13, flush=True)


if __name__ == "__main__":
    run()
