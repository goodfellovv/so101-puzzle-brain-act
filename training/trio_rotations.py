"""One learned pose readout over four weight-sharing views of a receptive field."""

import argparse

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import OUT, dataset, prepare
from training.kit_foreign_hand import DATA
from training.trio_focus import Focus, crop, measure, proposals, score, view
from training.trio_projection import encode, rows
from training.trio_reference import prints
from training.trio_transfer import read


class MultiFocus(nn.Module):
    def __init__(self):
        super().__init__()
        self.single = Focus()
        self.combine = nn.Linear(18, 4)

    def evidence(self, rgb, initial):
        images = torch.cat([rgb.rot90(r, (-2, -1)) for r in range(4)])
        x = self.single(images, initial.repeat(4, 1))
        return torch.cat([initial, *x.chunk(4)], 1)

    def forward(self, rgb, initial):
        return self.combine(self.evidence(rgb, initial))


def regression(m, frames, labels, first):
    x, y = [], []
    for i in range(0, len(labels), 8):
        pack = slice(i, i + 8)
        guess = first[pack].flatten(0, 1)
        rgb, _ = crop(
            frames[pack].repeat_interleave(4, 0), guess[:, :2], torch.zeros(len(guess))
        )
        signal = m.evidence(rgb, guess[:, 2:])
        truth = labels[pack].flatten(0, 1)
        delta = (truth[:, :2] - guess[:, :2]) / 0.004
        keep = delta.norm(dim=1) < 2
        rotation = 4 * truth[:, 3]
        val = torch.cat([delta, torch.stack([rotation.cos(), rotation.sin()], 1)], 1)
        x.append(signal[keep])
        y.append(val[keep])
    return torch.cat(x), torch.cat(y)


@torch.no_grad()
def fit():
    v = view()
    m = MultiFocus()
    m.single.load_state_dict(read("k49"))
    x, y, a, b = torch.load(DATA, weights_only=True, mmap=True)
    old, t = dataset("train")
    orig = old[:512, 1], t[:512]
    sources = []
    for (images, labels), unknown in [(orig, False), ((x, y), True)]:
        first = proposals(v, images, labels, unknown)
        sources.append(regression(m, images, labels, first))
    z, target = (torch.cat(t) for t in zip(*sources, strict=True))
    z = F.pad(z, (0, 1), value=1)
    w = torch.linalg.solve(z.T @ z + 0.65 * torch.eye(19), z.T @ target)
    m.combine.weight.copy_(w[:-1].T)
    m.combine.bias.copy_(w[-1])
    path = OUT / "k51.pt"
    torch.save(m.state_dict(), path)
    print("freeze", len(z), checksum(path), flush=True)
    k, t = dataset("dev")
    dev = [(k[:, 1], t, proposals(v, k[:, 1], t)), (a, b, proposals(v, a, b, True))]
    score(m.single, dev)
    print("gate", score(m, dev)[0] == 0, flush=True)


def evaluate(digest):
    if digest != checksum(OUT / "k51.pt"):
        raise ValueError("Readout changed")
    m = MultiFocus()
    m.load_state_dict(read("k51"))
    v = view()
    extra = encode(F.linear(rows(prints(2)), read("k45")[1]))
    v.appearance.keys = nn.Parameter(torch.cat([v.appearance.keys, extra]))
    x, y = dataset("trio-dev")
    dev = x[:, 1], y, proposals(v, x[:, 1], y)
    print("on dogs", measure(m, dev, False), flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate")
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.evaluate)
    else:
        fit()
