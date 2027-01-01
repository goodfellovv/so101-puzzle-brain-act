"""Combine the independent ACT comparison and recurrent value estimates."""

import argparse

import torch

from brain_act.kit import PartialValue
from evaluate import checksum
from reference_policy import build
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from training.vegetables import ARCHIVE, MANIFEST
from unseen_setup import install

DIGESTS = {
    "u120-package": "a7aa49cbd6f2a70f9d6f368ddbe1c1f81580ce60eebe8f2b721596829c832349",
    "u116": "94e5b26235954f1c84de55215798cfb3e190f9a4d18099329d089527cf0f98a1",
}


def combine():
    for label, digest in DIGESTS.items():
        assert checksum(MODELS / f"{label}.pt") == digest
    package = read(MODELS / "u120-package.pt")
    decision = read(MODELS / "u116.pt")
    PartialValue().load_state_dict(decision)
    learned = package["core"]["base"]
    for k, v in decision.items():
        target = "brain.outcome." + k
        assert target in learned and v.shape == learned[target].shape
        learned[target] = v
    return package


@torch.inference_mode()
def verify(path):
    before = build(install(read(MODELS / "u120-package.pt"), ARCHIVE, MANIFEST))
    after = build(install(read(path), ARCHIVE, MANIFEST))
    torch.testing.assert_close(
        before.act.state_dict(), after.act.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        after.brain.outcome.state_dict(), read(MODELS / "u116.pt"), rtol=0, atol=0
    )

    def vision(brain):
        return {
            k: v for k, v in brain.state_dict().items() if not k.startswith("outcome.")
        }

    torch.testing.assert_close(
        vision(before.brain), vision(after.brain), atol=0, rtol=0
    )
    print("verified recurrent state, rest of brain, ACT", flush=True)
    total = 0
    for group in ("", "trio-", "blind-"):
        signals, _ = read(DATA / f"u20-{group}dev-0.pt")
        count = 0
        for batch in signals[:40].float().split(4):
            a = before.brain.inventory.decode(batch)
            b = after.brain.inventory.decode(batch)
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            count += len(batch)
        print(group, "matched", count, flush=True)
        total += count
    assert total == 120


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--package-only", action="store_true")
    args = p.parse_args()
    path = MODELS / "u126-package.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save(combine(), path)
    print("sealed", checksum(path), flush=True)
    if not args.package_only:
        verify(path)
