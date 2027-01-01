"""Fit one print-to-wrist attention matrix shared by all kits and orientations."""

import torch
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import feature
from training.kit_data import prepare
from training.train_brain import ALL, BASES, token
from training.trio_reference import rotate, similarity
from training.unseen_grip_data import MODELS
from training.unseen_grip_fit import groups


def index():
    # Offline only. Regroup six projections of a printed cube by relative pose.
    return torch.tensor([[token(b.T @ a) for b in BASES] for a in ALL])


def six(art, sign, permutation):
    rotated = rotate(art, sign).reshape(4, 24, 3, 256)
    return rotated[:, permutation].transpose(-2, -3).flatten(-2)


def pixels(v):
    return F.avg_pool2d(v[:, :, :108, :112], 4).flatten(2) * 2 - 1


def bank(state, art):
    prints = six(art, state["direction"], state["index"])
    projected = prints @ state["projection"].T
    return feature(projected, state["reliability"])


@torch.inference_mode()
def fit():
    best = -1
    batch = list(groups("train"))
    views = torch.cat([pixels(v.float() / 255) for _, v, t in batch])
    for sign in (-1, 1):
        inputs = []
        order = index()
        for art, _, t in batch:
            ref = six(art, sign, order)
            inputs.append(ref[t[:, 0].long(), t[:, 1].long()])
        rho = similarity(views, torch.cat(inputs))
        peak = rho.amax(1)
        quality = float(peak.square().mean())
        print("train", sign, quality, peak.max().item(), flush=True)
        if quality > best:
            best = quality
            state = {
                "direction": sign,
                "index": order,
                "projection": (rho * 39).softmax(-1),
                "reliability": ((peak - 0.42) * 15).sigmoid(),
            }
    return state


@torch.inference_mode()
def main():
    prepare()
    dest = MODELS / "u05.pt"
    if dest.exists():
        raise FileExistsError(dest)
    state = fit()
    torch.save(state, dest)
    miss = total = 0
    for art, views, t in groups("dev"):
        index = t[:, 0].long()
        query = feature(pixels(views.float() / 255), state["reliability"])
        score = query @ bank(state, art).flatten(0, 1).T
        pred = score.reshape(-1, 4, 24)[torch.arange(len(index)), index].argmax(1)
        wrong = pred != t[:, 1]
        print("eval", int(wrong.sum()), len(index))
        miss += int(wrong.sum())
        total += len(index)
    print("incorrect", miss, total, checksum(dest))


if __name__ == "__main__":
    main()
