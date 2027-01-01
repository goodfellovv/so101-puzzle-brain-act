"""Install the learned site prior and the contextual wrist query into a portable policy."""

import numpy as np
import torch

from brain_act.pointing import ContextFocus
from evaluate import checksum
from library_scene import ROOT
from reference_policy import build
from reference_setup import MANIFEST as DOGS
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_neighbor_check import DEST, predict
from unseen_setup import install

DIGESTS = {
    "u22-package": "ccb36f94d70462b0221f6dbbe55c5f19cc7399be83991a61a50db029a303bab7",
    "u29": "d0c43fd8808369e473a9b1ac1aafa91d3ff86299ecd7688a880f3e89a1eeee78",
    "u42": "36a8bd144054c3b6e1fdf542cb2e37bdeb8b703532bf2f75f7e8d6a9d73b2544",
    "u38": "862e4e1afaa0cf70f816f05530ea77d2c41ce90c3b34a0c5663e5b8dc431ad31",
}


def read(name):
    path = MODELS / (name + ".pt")
    if checksum(path) != DIGESTS[name]:
        raise ValueError(f"{name} changed")
    return torch.load(path, weights_only=True, mmap=True)


def package(retry=False):
    data = read("u22-package")
    core = data["core"]
    for k, v in read("u29").items():
        core["base"]["brain.site." + k] = v
    core["context_focus"] = read("u42")
    if retry:
        for k, v in read("u38").items():
            core["base"]["brain.outcome." + k] = v
    return data


@torch.inference_mode()
def run(package_only=False):
    prepare()
    dest = MODELS / "u43-package.pt"
    if not dest.exists():
        torch.save(package(), dest)
    data = torch.load(dest, weights_only=True, mmap=True)
    print("package", checksum(dest), flush=True)
    if package_only:
        return
    weights = install(data, ROOT / "dogs.zip", DOGS)
    act = build(weights).act
    assert isinstance(act.focus, ContextFocus)
    truth = torch.tensor(np.load(DEST / "labels.npy"), dtype=torch.float32)
    rows = []
    for i in range(0, len(truth), 32):
        frames = torch.from_numpy(np.load(DEST / f"views-{i:03}.npy", mmap_mode="c"))
        for j in range(0, len(frames), 2):
            rows.append(predict(act, frames[j : j + 2], truth[i + j : i + j + 2]))
        print(i + 32, "frames", flush=True)
    values = torch.cat(rows)
    _before, d, yaw = values[truth[..., 5] == 0].unbind(1)
    result = int(((d >= 3) | (yaw >= 10)).sum()), int((d > 10).sum())
    print(len(d), "miss, gross", result, "p95", float(d.quantile(0.95)), flush=True)
    assert len(d) == 960 and result == (19, 3)
    print("passed True", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--package-only", action="store_true")
    run(parser.parse_args().package_only)
