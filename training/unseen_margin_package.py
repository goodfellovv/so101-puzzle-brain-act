"""Portable enrollment and verification after training ACT's additional visual field."""

import numpy as np
import torch

from brain_act.boundary import Margin
from evaluate import checksum
from library_scene import ROOT
from reference_policy import build
from reference_setup import MANIFEST
from training.kit_data import prepare
from training.unseen_border_check import groups, score
from training.unseen_grip_data import DATA, MODELS
from training.unseen_neighbor_check import predict
from unseen_setup import install


def package():
    source = MODELS / "u43-package.pt"
    margin = MODELS / "u55.pt"
    assert (
        checksum(source)
        == "af7be5f4ff4f8f4de00479d3e7826e621c8a8b959e3f850638d9792adc9a866a"
    )
    assert (
        checksum(margin)
        == "ba86873cdd64777951020755102c576dfe206bafbfbf886b3f8b83ae55d435d0"
    )
    model = torch.load(source, weights_only=True, mmap=True)
    model["core"]["margin"] = torch.load(margin, weights_only=True)
    return model


@torch.inference_mode()
def run(only=False):
    prepare()
    dest = MODELS / "u58-package.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.save(package(), dest)
    print("sealed", checksum(dest), flush=True)
    if only:
        return
    public = torch.load(dest, weights_only=True, mmap=True)
    state = install(public, ROOT / "dogs.zip", MANIFEST)
    act = build(state).act
    assert isinstance(act.attention.propose, Margin)
    old = torch.from_numpy(np.load(DATA / "u55.npy"))
    all_rows = []
    for frames, labels in groups():
        all_rows.append(predict(act, frames, labels))
        if not len(all_rows) % 24:
            print("probed", 2 * len(all_rows), flush=True)
    values = torch.cat(all_rows)[:, -1]
    assert torch.equal(values, old)
    print("identical", len(values), score(values))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--package-only", action="store_true")
    run(parser.parse_args().package_only)
