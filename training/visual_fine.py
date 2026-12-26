"""Refine top-camera attention and train on the resulting simulated observations."""

import argparse
from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.jigsaw import ContrastPuzzle, FinePuzzle, TablePuzzle
from training.visual_camera import dataset, fit_proposals, measure
from training.visual_tiles import OUT
from training.visual_turns import links, relative_target

TRAIN_SEED = 714986


def refine(net, data):
    frames, xy, _ = data
    opt = torch.optim.AdamW(net.refine.parameters(), lr=0.003)
    for it in range(1, 401):
        ids = torch.randint(len(frames), (12,))
        offset = torch.randn(len(ids), 4, 2).clamp(-3, 3) * 0.23
        view = net.attention_input(frames[ids].float() / 255)
        views = net.sample(view, xy[ids] / 8 - offset, net.wide)
        adjust = net.adjust(views)
        loss = F.smooth_l1_loss(adjust, offset, beta=0.08)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            yield it


@torch.no_grad()
def training_views(net, data):
    frames, xy, turns = data
    observations = [net.extract(x.float() / 255) for x in frames.split(16)]
    tiles, centers = (torch.cat(z) for z in zip(*observations, strict=True))
    ids = torch.cdist(centers * 8, xy).argmin(-1)
    valid = (ids.sort(1).values == torch.arange(4)).all(1)
    ordered = tiles[torch.arange(len(ids))[:, None], ids.argsort(1)]
    return ordered[valid], turns[valid]


def adapt(net, data):
    tiles, turns = training_views(net, data)
    print("training frames with all four proposals", len(tiles))
    opt = torch.optim.AdamW(net.puzzle.parameters(), lr=0.001)
    for it in range(1, 301):
        ids = torch.randint(len(tiles), (32,))
        order = torch.rand(32, 4).argsort(1)
        x = tiles[ids[:, None], order]
        t = turns[ids[:, None], order]
        y = relative_target(order, t)
        scores = net.puzzle.edges(x)
        pred = net.puzzle.place(scores.softmax(-1))
        loss = F.cross_entropy(pred.flatten(0, 1), y.flatten()) + F.cross_entropy(
            scores.flatten(0, 1), links(y).flatten()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.puzzle.parameters(), 3)
        opt.step()
        if it % 25 == 0:
            yield it


def train(contrast=True):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    torch.manual_seed(TRAIN_SEED)
    data = dataset("standard/train")
    valid = dataset("standard/validation")
    print("seed", TRAIN_SEED, "contrast", contrast, flush=True)
    if not contrast:
        old = TablePuzzle()
        old.load_state_dict(torch.load(OUT / "camera.pt", weights_only=True))
        print("V06 on standard", measure(old, valid), flush=True)
    net = ContrastPuzzle() if contrast else FinePuzzle()
    name = "contrast.pt" if contrast else "fine.pt"
    net.puzzle.load_state_dict(torch.load(OUT / "turns.pt", weights_only=True))
    best = (-1, -1, -1000)
    saved = None
    for phase, updates in [
        ("coarse", fit_proposals(net, data, 250)),
        ("refine", refine(net, data)),
        ("adapt", adapt(net, data)),
    ]:
        for it in updates:
            metric = measure(net, valid)
            print(phase, it, metric, flush=True)
            quality = (metric["full"], metric["within_3px"], -metric["median_px"])
            if quality > best:
                best = quality
                saved = deepcopy(net.state_dict())
                torch.save(saved, OUT / name)
            if quality[0] >= 0.6 * metric["n"] and quality[1] >= 0.9 * metric["n"]:
                return
            if phase == "coarse" and quality[1] >= 0.95 * metric["n"] and it >= 100:
                break
            if (
                not contrast
                and phase == "refine"
                and it == 200
                and metric["median_px"] > 5
            ):
                raise RuntimeError("V07 localization deteriorated")
        if contrast and phase == "coarse" and best[2] < -5:
            raise RuntimeError("Outside the refinement training range")
        net.load_state_dict(saved)
    raise RuntimeError("fine attention criterion not reached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v07", action="store_true")
    train(contrast=not parser.parse_args().v07)
