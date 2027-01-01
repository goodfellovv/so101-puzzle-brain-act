"""Freeze the transferable U22 package before the next print sheet exists."""

import torch

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_detail import field
from training.unseen_grip_data import MODELS

BASE = "1efcac12b3e0143bdcc31adb694856b622c9f6500cc1395a2cdbaca0546f8a3e"
HEAD = "51ad6887b7351e5264c11951fe45116c5d2a42895ded036ed4034c571e97c8ec"


def main():
    prepare()
    original = MODELS / "u14-package.pt"
    learned = MODELS / "u20.pt"
    dest = MODELS / "u22-package.pt"
    if checksum(original) != BASE or checksum(learned) != HEAD:
        raise ValueError("Source weights changed")
    if dest.exists():
        raise FileExistsError(dest)
    package = torch.load(original, weights_only=True, mmap=True)
    package["core"]["field"] = field()
    package["core"]["detail"] = torch.load(learned, weights_only=True)
    torch.save(package, dest)
    print("Frozen package", dest, checksum(dest))


if __name__ == "__main__":
    main()
