"""Store contrast evidence on historical learning data, never on a new kit."""

import gc
from pathlib import Path

import numpy as np
import torch

from contrast_policy import ContrastHead, ContrastView

DATA = Path("data/unseen")
ROOT = Path("data/library")


def read(path):
    return torch.load(path, weights_only=True, mmap=True)


@torch.inference_mode()
def encode(view, x, y):
    # The labels below are used only as training targets.
    identity = y[:, :, 4].long()
    target = torch.nn.functional.one_hot(identity, 12).amax(1).reshape(-1, 3, 4).float()
    signals = []
    for images in x.split(4):
        _, _, h, a, _ = view.retrieve((images.float() / 255 - 0.55) * 3)
        signals.append(ContrastHead.signals(h, a).half())
    return torch.cat(signals), target


def save(name, group, values):
    dest = DATA / f"u18-{name}-{group}.pt"
    torch.save(values, dest)
    print(dest, len(values[0]), flush=True)


@torch.inference_mode()
def collect():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    model = read("checkpoints/library/k56.pt")
    prefix = "brain.view."
    state = {
        k.removeprefix(prefix): v
        for k, v in model["base"].items()
        if k.startswith(prefix)
    }
    state["appearance.keys"] = model["top"]
    view = ContrastView().eval()
    view.load_state_dict(state)
    for dev, n in ((0, 8), (1, 4)):
        split = "dev" if dev else "train"
        for group in range(n):

            def get(idx, dev=dev):
                return read(ROOT / f"k54-{dev}-{idx}.pt")

            x, t, keys = get(group)
            view.appearance.keys.data.copy_(keys)
            save(split, group, encode(view, x, t))
            hidden = 1 + group % 2
            sl = slice(24 * hidden, 24 * (hidden + 1))
            view.appearance.keys.data[sl].copy_(get((group + 1) % n)[2][sl])
            sig, y = encode(view, x, t)
            y[:, hidden] = 0
            save("blind-" + split, group, (sig, y))
            gc.collect()
        view.appearance.keys.data.copy_(model["top"])
        label = "trio-" + split
        labels = torch.tensor(
            np.load(ROOT / f"{label}-labels.npy"), dtype=torch.float32
        )
        frames = torch.from_numpy(np.load(ROOT / f"{label}.npy", mmap_mode="c"))
        for g, (x, y) in enumerate(
            zip(frames[:, 0].split(128), labels.split(128), strict=True)
        ):
            save(label, g, encode(view, x, y))
            gc.collect()


if __name__ == "__main__":
    collect()
