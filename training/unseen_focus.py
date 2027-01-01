"""U35. Frozen wrist features for positioning generalization in MuJoCo."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import OUT, dataset, prepare
from training.neural_priority import SITES
from training.trio_projection import encode, rows
from training.trio_sources import printed
from training.trio_wrist_data import config, data
from training.unseen_grip_data import DATA, MODELS
from training.unseen_neighbors import DEST as CAPTURE


def source(act, split):
    v = act.attention
    if split == "neighbors":
        truth = torch.tensor(np.load(CAPTURE / "labels.npy"), dtype=torch.float32)
        for i in range(0, len(truth), 32):
            frames = torch.from_numpy(
                np.load(CAPTURE / f"views-{i:03}.npy", mmap_mode="c")
            )
            for j in range(0, len(frames), 2):
                a, b, c = frames[j : j + 2].float().permute(0, 1, 4, 2, 3).unbind(1)
                grid, color, _ = act.adapt.grid(
                    a / 255, act.adapt.initial().expand(len(a), -1)
                )
                pair = torch.stack(
                    [act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1
                )
                yield (v.fuse(pair) - 0.55) * 3, truth[i + j : i + j + 2]
    elif split in {"procedural", "synthetic-train"}:
        dev = split == "procedural"
        _, count, block, seed, first = config(dev)
        x, y = data(dev)
        projection = torch.load(OUT / "k45.pt", weights_only=True)[1]
        for i in range(count):
            ids = np.random.default_rng([seed, i, 640]).permutation(4)
            y[i, :, 4] = torch.from_numpy(ids) + 8
        for i in range(0, count, 4):
            if not i % block:
                keys = encode(F.linear(rows(printed(first + i // block)), projection))
                v.appearance.keys[48:].copy_(keys)
            yield (x[i : i + 4].float() / 255 - 0.55) * 3, y[i : i + 4]
    else:
        x, y = dataset(split)
        for frames, labels in zip(x[:, 1].split(4), y.split(4), strict=True):
            yield (frames.float() / 255 - 0.55) * 3, labels


def features(act, frame, truth):
    v = act.attention
    att, ix, h, _, _ = v.retrieve(frame)
    ids = truth[:, :, 4].long()
    key = att.gather(1, ids[..., None].expand(-1, -1, att.shape[-1]))
    coords = SITES[ix] + h[:, :, 1:3] * 0.008
    base = key @ coords
    glimpses = v.positions[ix] + 4 * h[:, :, 1:3]
    query = key @ torch.cat([glimpses, h[:, :, 3:]], -1)
    query = query.reshape(-1, 4)
    grid = (act.window + query[:, None, None, :2] - 79.5) / 80
    patch = F.grid_sample(frame.repeat_interleave(4, 0), grid, align_corners=False)
    z = act.focus.read(patch)
    axis = query[:, 2:]
    original = act.focus.decode(torch.cat([z, axis], 1)) + F.pad(axis, (2, 0))
    translation = ((truth[:, :, :2] - base) / 0.004).view(-1, 2)
    theta = 4 * truth[..., 3].flatten()
    target = torch.cat([translation, theta.cos()[:, None], theta.sin()[:, None]], 1)
    return z, query, original, target


def metrics(values, label="estimate"):
    p = values[..., :2].norm(dim=-1) * 4
    angle = values[..., 2].abs()
    miss = (p >= 3) | (angle >= 10)
    result = int(miss.sum()), int((p > 10).sum()), float(p.quantile(0.95))
    print(label, "n", len(p), "miss, gross, p95", result, flush=True)
    return result


def error(pred, target):
    delta = pred[:, :2] - target[:, :2]
    unit = F.normalize(pred[:, 2:], dim=1)
    yaw = (unit * target[:, 2:]).sum(-1).clamp(-1, 1).acos() * 45 / torch.pi
    return torch.cat([delta, yaw[:, None]], -1)


@torch.inference_mode()
def extract():
    prepare()
    act = load(OUT / "k56.pt").act.core
    for split in ["dev", "trio-dev", "neighbors", "train", "trio-train", "procedural"]:
        path = DATA / f"u35-{split}.pt"
        if path.exists():
            print("existing", split, checksum(path), flush=True)
            continue
        chunks = []
        n = 0
        for frame, t in source(act, split):
            batch = features(act, frame, t)
            if split == "neighbors":
                use = t[..., 5].flatten() == 0
                batch = tuple(z[use] for z in batch)
            chunks.append(batch)
            n += len(frame)
            if not n % 192:
                print(split, n, flush=True)
        joint = tuple(torch.cat(t) for t in zip(*chunks, strict=True))
        before = metrics(error(*joint[-2:]), split)
        if split == "neighbors":
            assert before[:2] == (41, 3)
        temp = path.with_suffix(".tmp.pt")
        torch.save(joint, temp)
        temp.rename(path)
        print(path, checksum(path), flush=True)


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.appearance = nn.Sequential(
            nn.LayerNorm(576), nn.Linear(576, 20), nn.SiLU()
        )
        self.mix = nn.Sequential(nn.Linear(28, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(self, z, query, initial):
        location = (query[:, :2] - 79.5) / 40
        inputs = torch.cat([self.appearance(z), location, query[:, 2:], initial], 1)
        return self.mix(inputs) + initial


def groups(*splits):
    return tuple(
        torch.cat(v)
        for v in zip(
            *(
                torch.load(DATA / f"u35-{s}.pt", weights_only=True, mmap=True)
                for s in splits
            ),
            strict=True,
        )
    )


@torch.no_grad()
def score(net, group, label):
    z, q, initial, target = group
    pred = net(z, q, initial) if net is not None else initial
    return metrics(error(pred, target), label)


def better(old, new):
    return new[0] <= 0.8 * old[0] and new[1] <= old[1]


def fit():
    prepare()
    torch.manual_seed(56492032)
    dest = MODELS / "u35.pt"
    if dest.exists():
        raise FileExistsError(dest)
    dev = groups("dev", "trio-dev")
    x = groups("train", "trio-train")
    valid = (x[3][:, :2].norm(dim=-1) <= 2.0).float()
    before = score(None, dev, "base")
    best = None
    last = 0
    net = Spatial()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for step in range(1, 851):
        ids = torch.multinomial(valid, 96, replacement=True)
        z, q, initial, target = [item[ids] for item in x]
        pred = net(z, q, initial)
        err = F.smooth_l1_loss(pred, target, beta=0.35, reduction="none")
        loss = err[:, :2].mean() + 0.16 * err[:, 2:].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step in (250, 500):
            opt.param_groups[0]["lr"] *= 0.45
        if not step % 25:
            candidate = score(net, dev, step)
            key = (
                not better(before, candidate),
                candidate[0] + 3 * candidate[1],
                candidate[2],
            )
            if best is None or key < best:
                last, best = step, key
                torch.save(net.state_dict(), dest)
            if step - last >= 175:
                break
    net.load_state_dict(torch.load(dest, weights_only=True))
    passed = better(before, score(net, dev, "chosen"))
    print("step", last, "model", checksum(dest), flush=True)
    for name in ("procedural", "neighbors"):
        held = groups(name)
        a = score(None, held, name)
        b = score(net, held, name)
        passed &= better(a, b) if name == "neighbors" else b[0] <= a[0] and b[1] <= a[1]
    print("passed", passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", action="store_true")
    if p.parse_args().fit:
        fit()
    else:
        extract()
