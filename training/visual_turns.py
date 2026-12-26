"""Learn relative poses from RGB, using shuffled fragments with independent turns."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.jigsaw import RelativePuzzle
from training.visual_sets import DEVELOPMENT, development
from training.visual_tiles import OUT, VALID_SEED, measure, sample, validation, variants

TRAIN_SEED = 255013


def scramble(tiles, slots, turns):
    # All geometry and correspondences below are *training labels*. The
    # network sees only the shuffled and turned pixels.
    b = len(slots)
    all_views = torch.stack([tiles.rot90(i, (-2, -1)) for i in range(4)], 2)
    x = all_views[torch.arange(b)[:, None], torch.arange(4), turns]
    return x, relative_target(slots, turns)


def relative_target(slots, turns):
    cells = torch.arange(4).reshape(2, 2)
    rotation = torch.stack([cells.rot90(k).flatten().argsort() for k in range(4)])
    relative = (turns[:, :1] - turns) % 4
    target = relative * 4 + rotation[turns[:, :1], slots]
    return target


def draw(images, n):
    tiles, slots = sample(images, n)
    return scramble(tiles, slots, torch.randint(4, (n, 4)))


def links(target):
    # The canonical 2x2 grid has four internal pairs. Each exposed edge has
    # class 16, otherwise the label is the adjoining side in the input.
    cell, fix = target % 4, target // 4
    d = (torch.arange(4) - fix[:, :, None]) % 4
    index = (cell[:, :, None] * 4 + d).flatten(1)
    neighbor = torch.full((16,), -1)
    for a, b in ((1, 7), (2, 8), (6, 12), (9, 15)):
        neighbor[a] = b
        neighbor[b] = a
    matches = neighbor[index]
    inverse = index.argsort(1)
    return torch.where(matches < 0, 16, inverse.gather(1, matches.clamp_min(0)))


def train(names):
    torch.manual_seed(TRAIN_SEED)
    pictures, dev, manifest = development(names)
    train = variants(pictures)
    holdout = validation(dev, VALID_SEED, draw)
    print("seed", TRAIN_SEED, VALID_SEED, "images", manifest, flush=True)
    net = RelativePuzzle()
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    best = -1
    OUT.mkdir(exist_ok=True, parents=True)
    for it in range(1, 601):
        x, y = draw(train, 32)
        labels = links(y)
        scores = net.edges(x)
        # Curriculum on the training graph only. Validation and forward()
        # always use predicted correspondence, including at the first update.
        ratio = max(0.0, 1 - it / 200)
        weights = (1 - ratio) * scores.softmax(-1) + ratio * F.one_hot(labels, 17)
        logits = net.place(weights)
        placement = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        seam = F.cross_entropy(scores.flatten(0, 1), labels.flatten())
        opt.zero_grad()
        (placement + seam).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        opt.step()
        if it % 50 == 0:
            metric = measure(net, holdout)
            print("update", it, "teacher", round(ratio, 3), metric, flush=True)
            if metric["full"] > best:
                best = metric["full"]
                torch.save(net.state_dict(), OUT / "turns.pt")
            if best >= 0.70 * metric["n"] and not ratio:
                break
    net.load_state_dict(torch.load(OUT / "turns.pt", weights_only=True))
    control = measure(net, holdout, blank=True)
    print("best full", best, "control", control, flush=True)
    if best < 0.7 * metric["n"] or control["full"]:
        raise RuntimeError("relative pilot did not reach criterion")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", choices=DEVELOPMENT, default=["fruit"])
    train(p.parse_args().sets)
