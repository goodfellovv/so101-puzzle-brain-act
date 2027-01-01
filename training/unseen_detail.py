"""Finer visual evidence for training the initial inventory classifier."""

import numpy as np
import torch

from contrast_policy import ContrastHead, ContrastView
from detail_policy import DetailView
from training.kit_identity import offsets
from training.unseen_pairs import DATA, ROOT, read


def field():
    angles = (
        torch.arange(4)[:, None] * torch.pi / 2
        + torch.arange(-7, 8)[None] * torch.pi / 30
    )
    shifts = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    )
    return (offsets(angles)[:, :, None] + shifts[:, None, :]).flatten(1, 2)


def make():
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
    view = DetailView().eval()
    view.load_state_dict(state)
    view.register_buffer("field", field())
    return view, model["top"]


@torch.inference_mode()
def pilot():
    view, _ = make()
    x, y, keys = read(ROOT / "k54-0-0.pt")
    view.appearance.keys.copy_(keys)
    scores = [[], []]
    for img, target in zip(x.split(3), y.split(3), strict=True):
        frame = (img.float() / 255 - 0.55) * 3
        _, ix, features, old, _ = ContrastView.retrieve(view, frame)
        spots = view.positions[ix] + 4 * features[:, :, 1:3]
        fine = view.refine(frame, spots)
        xy = spots[:, :4] * 0.002 + torch.tensor([0.02, -0.16])
        dist = torch.cdist(xy, target[:, :, :2])
        right = target[:, :, 4].long().gather(1, dist.argmin(-1))
        for info, output in zip((old[:, :4], fine), scores, strict=True):
            current = info[:, :, :, :24].amax(-1)
            match = current.gather(-1, right[..., None])
            other = current.scatter(-1, right[..., None], -1000.0).amax(-1)
            margin = match.squeeze(-1) - other
            output.append(torch.where(dist.amin(-1) < 0.01, margin, -30.0))
    metrics = []
    for group in scores:
        margin = torch.cat(group)
        metrics.append((int((margin > 0).sum()), float(margin.mean())))
    print(
        "baseline and detailed",
        metrics,
        "out of",
        len(x) * 4,
        "passed",
        metrics[1] > metrics[0],
        flush=True,
    )


@torch.inference_mode()
def encode(view, x, y, hidden=None):
    ids = y[:, :, 4].long()
    target = torch.nn.functional.one_hot(ids, 12).amax(1).reshape(-1, 3, 4).float()
    signals, blind = [], []
    for images in x.split(3):
        _, _, h, a, _ = view.retrieve((images.float() / 255 - 0.55) * 3)
        signals.append(ContrastHead.signals(h, a[:, :, :12]).half())
        if hidden is not None:
            # One batched projection covers both registries. Renormalise the
            # logits and compute membership independently in each registry.
            alternate = a[:, :, :12].clone()
            alternate[:, :, hidden * 4 : (hidden + 1) * 4] = a[:, :, 12:]
            blind.append(ContrastHead.signals(h, alternate).half())
    if hidden is None:
        return torch.cat(signals), target
    excluded = target.clone()
    excluded[:, hidden] = 0
    return (torch.cat(signals), target), (torch.cat(blind), excluded)


def save(name, group, values):
    dest = DATA / f"u20-{name}-{group}.pt"
    torch.save(values, dest)
    print(dest, len(values[0]), flush=True)


@torch.inference_mode()
def collect():
    view, top = make()
    for dev, n in ((0, 8), (1, 4)):
        split = "dev" if dev else "train"
        for group in range(n):

            def get(idx, dev=dev):
                return read(ROOT / f"k54-{dev}-{idx}.pt")

            x, t, keys = get(group)
            hidden = 1 + group % 2
            sl = slice(24 * hidden, 24 * (hidden + 1))
            expanded = torch.cat([keys, get((group + 1) % n)[2][sl]])
            view.appearance.keys = torch.nn.Parameter(expanded)
            normal, blind = encode(view, x, t, hidden)
            save(split, group, normal)
            save("blind-" + split, group, blind)
        view.appearance.keys = torch.nn.Parameter(top)
        label = "trio-" + split
        labels = torch.tensor(
            np.load(ROOT / f"{label}-labels.npy"), dtype=torch.float32
        )
        frames = torch.from_numpy(np.load(ROOT / f"{label}.npy", mmap_mode="c"))
        for g, (x, y) in enumerate(
            zip(frames[:, 0].split(128), labels.split(128), strict=True)
        ):
            save(label, g, encode(view, x, y))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "collect":
        collect()
    else:
        pilot()
