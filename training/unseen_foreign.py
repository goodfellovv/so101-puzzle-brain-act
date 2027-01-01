"""Cross collection false positives in top-view evidence. Only training or dev frames."""

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from evaluate import checksum
from training.kit_data import prepare
from training.kit_unseen import patterns, spots
from training.trio_projection import encode, rows
from training.trio_sources import art
from training.unseen_detail import ROOT, make
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


def cards(seed, n=12):
    a = read(MODELS / "u58-package.pt")["projections"][0]
    keys = []
    for i in range(n):
        generate = (art, patterns, spots)[i % 3]
        raw = np.stack([generate(seed + i, j, 128)[:, ::-1] for j in range(6)], axis=1)
        rgb = np.stack(
            [
                np.asarray(Image.fromarray(x).resize((16, 16)))
                for x in raw.reshape(-1, 128, 128, 3)
            ]
        )
        ref = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 127.5 - 1
        keys.append(encode(F.linear(rows(ref), a)))
    return torch.cat(keys)


@torch.inference_mode()
def extract(view, x, y, keys, probes, hidden):
    view.appearance.keys = torch.nn.Parameter(torch.cat([keys, probes]))
    available = F.one_hot(y[:, :, 4].long(), 12).amax(1).reshape(-1, 3, 4).float()
    available[:, hidden] = 0
    values = []
    n = len(probes) // 24
    for frames in x.split(2):
        _, _, h, a, _ = view.retrieve((frames.float() / 255 - 0.55) * 3)
        visible = a[:, :, :12].unsqueeze(1).repeat(1, n, 1, 1, 1)
        visible[:, :, :, 4 * hidden : 4 * hidden + 4] = (
            a[:, :, 12:].unflatten(2, (n, 4)).transpose(1, 2)
        )
        obs = h.repeat_interleave(n, 0)
        values.append(ContrastHead.signals(obs, visible.flatten(0, 1)).half())
    signals = torch.cat(values)
    target = available.repeat_interleave(n, 0)
    return signals, target, hidden


@torch.inference_mode()
def outcomes(net, batch, n):
    x, y, index = batch
    predictions = [net.decode(z.float()) for z in x.split(24)]
    logits, count = [torch.cat(t) for t in zip(*predictions, strict=True)]
    hit = ((logits > 0) == y.bool()).all(-1) & (count.argmax(-1) == y.sum(-1))
    return (~hit[:, [index, 3 - index]]).reshape(-1, n, 2)


def run():
    prepare()
    net = ContrastHead()
    net.load_state_dict(read(MODELS / "u20.pt"))
    view, _ = make()
    probes = cards(9281245)
    results = []
    for g in range(4):
        dest = DATA / f"u72-{g}.pt"
        if not dest.exists():
            x, y, k = read(ROOT / f"k54-1-{g}.pt")
            batch = extract(view, x, y, k, probes, 1 + g % 2)
            torch.save(batch, dest.with_suffix(".tmp.pt"))
            dest.with_suffix(".tmp.pt").rename(dest)
        miss = outcomes(net, read(dest), 12)
        results.append(miss)
        print(g, checksum(dest), miss.sum((0, 1)).tolist(), flush=True)
    total = torch.cat(results)
    assert total.shape == (256, 12, 2)
    a, b = total.float().mean((0, 1))
    print("errors by family", total.view(256, 4, 3, 2).sum((0, 1)).tolist(), flush=True)
    print(
        "absent, retained",
        total.sum((0, 1)).tolist(),
        "out of",
        total.numel() // 2,
        "actionable",
        bool(a > 0.01 or b > 0.03),
        flush=True,
    )


if __name__ == "__main__":
    run()
