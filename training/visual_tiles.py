"""Self-supervised placement on separate artwork. No motor or fruit controller data."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from brain_act.jigsaw import Upright
from training.visual_sets import DEVELOPMENT, SIZE, development

OUT = Path("checkpoints/visual")
TRAIN_SEED = 381172
VALID_SEED = 610241


def variants(data):
    # Whole-image dihedral augmentations preserve the correct assembly.
    blocks = data.reshape(-1, 2, 2, 3, SIZE, SIZE)
    rotations = [blocks.rot90(k, (1, 2)).rot90(k, (-2, -1)) for k in range(4)]
    return torch.cat(rotations + [r.flip((2, -1)) for r in rotations]).reshape(
        -1, 4, 3, SIZE, SIZE
    )


def distort(x):
    b = len(x)
    z = x.flatten(0, 1)
    angle = (torch.rand(len(z)) - 0.5) * 0.09
    c, s = angle.cos(), angle.sin()
    rotation = torch.stack([c, s, -s, c], -1).reshape(-1, 2, 2)
    shift = (torch.rand(len(z), 2, 1) - 0.5) * 0.12
    grid = F.affine_grid(torch.cat([rotation, shift], -1), z.shape, align_corners=False)
    y = F.grid_sample(z, grid, padding_mode="border", align_corners=False).reshape_as(x)
    light = torch.rand(b, 1, 1, 1, 1) * 0.45 + 0.75
    tint = torch.rand(b, 1, 3, 1, 1) * 0.18 + 0.91
    local = torch.rand(b, 4, 1, 1, 1) * 0.1 + 0.95
    return (y * light * tint * local + torch.randn_like(y) * 0.012).clamp(0, 1)


def sample(images, b):
    ids = torch.arange(b) % len(images)
    ids = ids[torch.randperm(b)]
    slots = torch.rand(b, 4).argsort(1)
    return distort(images[ids[:, None], slots]), slots


def validation(images, seed, draw=sample):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return [draw(images, 32) for _ in range(8)]


@torch.inference_mode()
def measure(network, batches, blank=False):
    results = []
    for x, target in batches:
        if blank:
            x = x.mean(1, keepdim=True).expand_as(x)
        pred = network(x).argmax(-1)
        results.append(pred == target)
    correct = torch.cat(results)
    return {
        "pieces": int(correct.sum()),
        "full": int(correct.all(1).sum()),
        "n": len(correct),
    }


def train(names):
    torch.manual_seed(TRAIN_SEED)
    pictures, dev, manifest = development(names)
    train = variants(pictures)
    holdout = validation(dev, VALID_SEED)
    print("seed", TRAIN_SEED, VALID_SEED, "images", manifest, flush=True)
    net = Upright()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = -1
    OUT.mkdir(exist_ok=True, parents=True)
    for it in range(1, 301):
        x, y = sample(train, 32)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 25 == 0:
            metric = measure(net, holdout)
            print("update", it, metric, flush=True)
            if metric["full"] > best:
                best = metric["full"]
                torch.save(net.state_dict(), OUT / "upright.pt")
            if best >= 0.80 * metric["n"]:
                break
    net.load_state_dict(torch.load(OUT / "upright.pt", weights_only=True))
    control = measure(net, holdout, blank=True)
    print("best full", best, "control", control, flush=True)
    if best < 0.8 * metric["n"] or control["full"]:
        raise RuntimeError("upright pilot did not reach criterion")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", choices=DEVELOPMENT, default=["fruit"])
    train(p.parse_args().sets)
