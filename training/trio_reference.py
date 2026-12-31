"""Transfer in-hand orientation recognition from two kits using only flat reference art."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, prepare


def prints(which):
    folder, fmt = [
        (Path("scene/textures"), "cube_{}_face_{}.png"),
        (ROOT / "sim/textures", "story_{}.png"),
        (ROOT / "trio/textures", "dog_{}.png"),
    ][which]
    images = []
    for i in range(24):
        name = fmt.format(*divmod(i, 6)) if which == 0 else fmt.format(i)
        with Image.open(folder / name) as f:
            images.append(torch.tensor(np.array(f.convert("RGB").resize((16, 16)))))
    return torch.stack(images).permute(0, 3, 1, 2).float() / 127.5 - 1


def rotate(x, sign):
    return torch.stack([x.rot90(sign * r, (-2, -1)) for r in range(4)], 1).flatten(0, 1)


def held(test, novel):
    name = "dogs-held" if novel else "held"
    obs, _, labels = torch.load(ROOT / f"{name}-{int(test)}.pt", weights_only=True)
    orientation, _, piece = labels.long().T
    piece = piece - 8 if novel else piece
    if not ((piece >= 0) & (piece < (4 if novel else 8))).all():
        raise ValueError("Unexpected kit")
    return obs[:, :588].reshape(-1, 3, 196), piece, orientation


def similarity(query, reference):
    # Correlation over examples, shared by every colour. No pose parameters.
    def unit(x):
        return F.normalize((x - x.mean(0)).flatten(0, 1), dim=0)

    return unit(query).T @ unit(reference)


def feature(rgb, weight):
    # Normalize each learned patch jointly. Use colour and local contrast.
    x = rgb - 0.83 * (rgb * weight).sum(-1, True) / weight.sum()
    c = rgb - rgb.mean(-2, True)
    return F.normalize((torch.cat([x, c], -2) * weight).flatten(-2), dim=-1)


class PrintReader(nn.Module):
    """Learn a shared image projection and compare with any number of references."""

    def __init__(self):
        super().__init__()
        self.reliability = nn.Parameter(torch.zeros(196))
        self.align = nn.Parameter(torch.zeros(196, 256))
        self.register_buffer("direction", torch.ones(1, dtype=torch.int64))

    @torch.no_grad()
    def initialize(self, x, train):
        q, part, orientation = train
        idx = part * 24 + orientation
        quality = -1
        for sign in (-1, 1):
            patterns = rotate(x, sign).flatten(2)
            rho = similarity(q, patterns[idx])
            peak = rho.amax(1)
            value = float(peak.square().mean())
            print("rotation direction", sign, "training score", value, flush=True)
            if value > quality:
                quality = value
                self.direction.fill_(sign)
                self.align.copy_(rho * 32)
                self.reliability.copy_((peak - 0.54) * 11)

    def prototypes(self, images):
        pixels = images.flatten(2) @ self.align.softmax(-1).T
        return feature(pixels, self.reliability.sigmoid())

    def forward(self, query, references):
        return 48 * F.linear(feature(query, self.reliability.sigmoid()), references)


@torch.no_grad()
def accuracy(m, bank, test, groups):
    obs, part, orientation = test
    similarities = m(obs, m.prototypes(bank)).unflatten(-1, (-1, 24))
    idx = torch.arange(len(obs))
    # Known piece comes from the high-level goal. The second probe does not
    # condition on it and checks the inferred orientation over all identities.
    known = similarities[idx, part].argmax(1) == orientation
    any_id = similarities.flatten(1).argmax(1)
    free = any_id % 24 == orientation
    strict = free & (any_id // 24 == part)
    rates = []
    for k in range(groups):
        use = (part // 4) == k
        counts = [int(y[use].sum()) for y in (known, free, strict)]
        n = int(use.sum())
        rates.append(counts[0] / n)
        print(k, "conditioned, free, joint", counts, "/", n, flush=True)
    return min(rates), int(known.sum())


def fit():
    torch.manual_seed(531713)
    train = held(False, False)
    dev = held(True, False)
    printed = torch.cat([prints(0), prints(1)])
    m = PrintReader()
    m.initialize(printed, train)
    patterns = rotate(printed, int(m.direction))
    opt = torch.optim.AdamW(m.parameters(), lr=0.067, weight_decay=0.0007)
    best = (-1, -1)
    last = 0
    q, part, orientation = train
    for it in range(601):
        if it % 25 == 0:
            print("update", it, flush=True)
            score = accuracy(m, patterns, dev, 2)
            if score > best:
                best, last = score, it
                torch.save(m.state_dict(), OUT / "k44.pt")
            if best[0] >= 0.98 or it - last >= 150 or it == 600:
                break
        ids = torch.randint(len(q), (96,))
        inp = q[ids] + 0.025 * torch.randn_like(q[ids])
        logits = m(inp, m.prototypes(patterns))
        label = 24 * part[ids] + orientation[ids]
        same = logits.unflatten(1, (-1, 24))[torch.arange(len(ids)), part[ids]]
        loss = F.cross_entropy(same, orientation[ids])
        loss += 0.7 * F.cross_entropy(logits, label)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
        opt.step()
    print("best", last, best, "gate", best[0] >= 0.98, flush=True)
    print("K44", checksum(OUT / "k44.pt"), flush=True)


def evaluate(digest):
    path = OUT / "k44.pt"
    if checksum(path) != digest:
        raise ValueError("Reader changed since freezing")
    m = PrintReader()
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    bank = rotate(torch.cat([prints(0), prints(1)]), int(m.direction))
    if accuracy(m, bank, held(True, False), 2)[0] < 0.98:
        raise ValueError("Source gate failed")
    bank = rotate(prints(2), int(m.direction))
    print("new collection", digest, flush=True)
    result = accuracy(m, bank, held(True, True), 1)
    print("transfer gate", result[0] >= 0.98, flush=True)


if __name__ == "__main__":
    prepare()
    p = ArgumentParser()
    p.add_argument("--evaluate", metavar="SHA256")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        fit()
