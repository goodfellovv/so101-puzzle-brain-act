"""Fit top-camera attention. Held-out images enter only the full RGB forward pass."""

import torch
from torch.nn import functional as F

from brain_act.jigsaw import TablePuzzle
from training.visual_camera_data import CACHE
from training.visual_tiles import OUT
from training.visual_turns import relative_target

TRAIN_SEED = 673110


def dataset(split):
    return torch.load(CACHE / f"{split}.pt", mmap=True, weights_only=True)


def targets(net, xy):
    delta = xy[:, None] / 8 - net.grid[None, :, None]
    d = delta.square().sum(-1)
    w = (-d / (2 * 0.58**2)).softmax(1)
    shift = (delta * w.unsqueeze(-1)).sum(2) / w.sum(2, True).clamp_min(1e-10)
    return w.mean(-1), shift


@torch.inference_mode()
def measure(net, data):
    frames, xy, turns = data
    output = [net(x.float() / 255) for x in frames.split(16)]
    guesses, centers = (torch.cat(z) for z in zip(*output, strict=True))
    # Training/score only. The network has returned its final classification.
    dist = torch.cdist(centers * 8, xy)
    errors, ids = dist.min(-1)
    unique = (ids.sort(1).values == torch.arange(4)).all(1)
    complete = unique & (errors <= 3).all(1)
    expected = relative_target(ids, turns.gather(1, ids))
    good = (guesses.argmax(-1) == expected) & complete[:, None]
    return {
        "n": len(frames),
        "distinct": int(unique.sum()),
        "within_3px": int(complete.sum()),
        "median_px": round(float(errors.median()), 3),
        "pieces": int(good.sum()),
        "full": int(good.all(1).sum()),
    }


def fit_proposals(net, data, steps):
    frames, xy, _ = data
    low = torch.cat(
        [
            F.avg_pool2d(net.attention_input(a.float() / 255), 4)
            for a in frames.split(32)
        ]
    )
    weight, shift = targets(net, xy)
    opt = torch.optim.AdamW(net.propose.parameters(), lr=0.005)
    for it in range(1, steps + 1):
        idx = torch.randint(len(low), (12,))
        w = weight[idx]
        y = net.propose((low[idx] - 0.5) * 4).flatten(2).transpose(1, 2)
        nll = -(w * y[..., 0].log_softmax(1)).sum(1).mean()
        error = (shift[idx] - y[..., 1:]).square().sum(2)
        loss = nll + 1.6 * (error * w).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.propose.parameters(), 3)
        opt.step()
        if it % 50 == 0:
            yield it


def train():
    torch.manual_seed(TRAIN_SEED)
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    net = TablePuzzle()
    net.puzzle.load_state_dict(torch.load(OUT / "turns.pt", weights_only=True))
    net.puzzle.requires_grad_(False)
    data = dataset("train")
    valid = dataset("validation")
    best = (-1, -1)
    print(
        "seed",
        TRAIN_SEED,
        "train",
        len(data[0]),
        "validation",
        len(valid[0]),
        flush=True,
    )
    for it in fit_proposals(net, data, 600):
        metric = measure(net, valid)
        current = (metric["full"], metric["within_3px"])
        print("update", it, metric, flush=True)
        if current > best:
            best = current
            torch.save(net.state_dict(), OUT / "camera.pt")
        if current[0] >= 0.6 * metric["n"] and current[1] >= 0.9 * metric["n"]:
            return
    raise RuntimeError("full-frame criterion not reached")


if __name__ == "__main__":
    train()
