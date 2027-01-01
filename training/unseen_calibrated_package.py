"""Install the learned reliability gate, freeze, compare all held-out cell logits."""

import argparse

import torch

from brain_act.reliability import Mixture
from evaluate import checksum
from library_scene import ROOT
from reference_policy import build, load
from reference_setup import MANIFEST
from training.kit_data import prepare
from training.unseen_calibrate import compose
from training.unseen_grip_data import MODELS
from training.unseen_quadrants import common
from training.unseen_texture import read
from unseen_setup import install

DIGESTS = {
    "u58-package": "e9440d1fa0eb497f8b1f5a2014d3d8bf6ebec098b9f7cacdb65116af9182d3ba",
    "u69": "04c9bc992a6a2c21fd9185d763c0a1437b2ca7dece7010f695053e0695050eae",
    "u73": "4e00a14059b6f0ce9ac289e7c5df94ced09585b04e2d3c4fd82cfce3289a512a",
}


@torch.inference_mode()
def run(only):
    prepare()
    for name, value in DIGESTS.items():
        assert checksum(MODELS / (name + ".pt")) == value
    dest = MODELS / "u78-package.pt"
    if dest.exists():
        raise FileExistsError(dest)
    package = read(MODELS / "u58-package.pt")
    package["core"]["relations"] = read(MODELS / "u69.pt")
    package["core"]["calibration"] = read(MODELS / "u73.pt")
    torch.save(package, dest)
    print("sealed", checksum(dest), flush=True)
    if only:
        return
    original = compose(load(MODELS / "u22.pt").brain)
    original.fuse.load_state_dict(read(MODELS / "u73.pt"))
    probe = build(
        install(read(dest), ROOT / "dogs.zip", MANIFEST)
    ).brain.board.verify.judge
    assert isinstance(probe, Mixture)
    n = 0
    for g in range(8):
        x = common("u75", [g])[0]
        for z in x.split(48):
            assert torch.equal(original(z), probe(z))
            n += len(z)
    assert n == 5760
    print("bitwise identical", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--package-only", action="store_true")
    run(p.parse_args().package_only)
