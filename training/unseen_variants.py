"""Seal the exact two alternatives before the independent intervention and new artwork."""

import torch

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_integrate import package

U43 = "af7be5f4ff4f8f4de00479d3e7826e621c8a8b959e3f850638d9792adc9a866a"


def freeze():
    prepare()
    previous = MODELS / "u43-package.pt"
    dest = MODELS / "u44-package.pt"
    if checksum(previous) != U43:
        raise ValueError("Unexpected baseline")
    if dest.exists():
        raise FileExistsError(dest)
    original = torch.load(previous, weights_only=True, mmap=True)
    revised = package(retry=True)
    a, b = [m["core"]["base"] for m in (original, revised)]
    assert a.keys() == b.keys()
    changed = [key for key, value in b.items() if not torch.equal(value, a[key])]
    assert changed and all(name.startswith("brain.outcome.") for name in changed)
    for k in changed:
        a[k] = b[k]
    torch.testing.assert_close(original, revised, rtol=0, atol=0)
    print("changed only", changed, flush=True)
    torch.save(revised, dest)
    print("candidate", dest, checksum(dest), flush=True)


if __name__ == "__main__":
    freeze()
