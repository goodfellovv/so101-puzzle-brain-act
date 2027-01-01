"""Extend the left receptive field of the ACT attention proposal in a pilot."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import prepare
from training.neural_priority import SITES
from training.unseen_border import TRAIN
from training.unseen_border_check import actuator, groups, score
from training.unseen_grip_data import DATA, MODELS
from training.unseen_neighbor_check import predict
from training.unseen_neighbors import DEST as NEIGHBORS


class Boundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(
            nn.Linear(15, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 6)
        )
        self.residual = nn.Linear(15, 5)
        with torch.no_grad():
            self.residual.weight.zero_()
            self.residual.bias.zero_()

    def forward(self, x):
        original = x[..., -5:]
        z = self.vote(x)
        gate = z[..., 5:].sigmoid()
        new = self.residual(x) + z[..., :5]
        return original * (1 - gate) + new * gate


class Margin(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x):
        fields = self.encoder(F.pad(x, (8, 0, 0, 0), mode="replicate"))
        values = fields[..., :3].permute(0, 2, 3, 1).flatten(2)
        margin = self.head(values).transpose(1, 2).unsqueeze(-1)
        return torch.cat([margin, fields[..., 3:]], -1)


@torch.no_grad()
def extract():
    prepare()
    dest = DATA / "u55-features.pt"
    if dest.exists():
        raise FileExistsError(dest)
    act = actuator()
    rows = []
    for frames, labels in groups(TRAIN):
        a, b, c = frames.float().permute(0, 1, 4, 2, 3).unbind(1)
        grid, white, _ = act.adapt.grid(a / 255, act.adapt.initial().expand(len(a), -1))
        pair = torch.stack([act.adapt.sample(x / 255, grid, white) for x in (b, c)], 1)
        frame = (act.attention.fuse(pair) - 0.55) * 3
        h = act.attention.propose(
            F.pad(frame[..., :28], (8, 0, 0, 0), mode="replicate")
        )
        values = h.permute(0, 2, 3, 1).flatten(2).contiguous()
        assert values.shape == (len(a), 34, 15)
        rows.append((values, labels))
        if not len(rows) % 24:
            print(2 * len(rows), "encoded", flush=True)
    inputs, truth = (torch.cat(t) for t in zip(*rows, strict=True))
    torch.save((inputs, truth), dest)
    print("features", checksum(dest), flush=True)


def examples(x, truth):
    delta = (truth[:, None, :, :2] - SITES[::34][None, :, None]) / 0.008
    r = torch.stack([delta[..., 0].clamp_min(0), delta[..., 1]], -1).norm(dim=-1)
    distance, idx = r.min(-1)
    angle = 4 * truth[:, :, 3].gather(1, idx)
    off = delta.gather(2, idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    target = torch.cat([off, angle.cos()[..., None], angle.sin()[..., None]], -1)
    return x, distance, target


@torch.no_grad()
def validation(model, batch):
    x, d, y = batch
    out = model(x)
    idx = out[..., 0].argmax(1)
    i = torch.arange(len(x))
    err = 8 * (out[i, idx, 1:3] - y[i, idx, :2]).norm(dim=-1)
    ok = (err < 3.0) & (d[i, idx] <= 0.9)
    high = torch.where(d > 1.3, out[..., 0], -100).amax(1)
    return int(ok.sum()), int((high > 0).sum()), float(err.median())


def train():
    prepare()
    torch.manual_seed(13057022)
    dest = MODELS / "u55.pt"
    if dest.exists():
        raise FileExistsError(dest)
    x, y = torch.load(DATA / "u55-features.pt", weights_only=True)
    assert len(x) == 576
    training = examples(x[:480], y[:480])
    control = examples(x[480:], y[480:])
    model = Boundary()
    old = validation(lambda x: x[..., -5:], control)
    print("baseline hit, spurious, median", old, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    best = None
    for i in range(1, 551):
        idx = torch.randint(0, 480, (64,))
        inp, d, answer = [a[idx] for a in training]
        pred = model(inp)
        suitable = d < 1.15
        conf = (-16 * d.square() / 9).exp()
        heat = F.binary_cross_entropy_with_logits(pred[..., 0], conf, reduction="none")
        errors = F.smooth_l1_loss(pred[..., 1:], answer, beta=0.22, reduction="none")
        guide = 0.16 * (pred - inp[..., -5:]).abs().mean(-1)
        loss = (
            (heat * (1 + 4 * conf)).mean()
            + errors[suitable].mean()
            + guide[~suitable].mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        if i % 25 == 0:
            s = validation(model, control)
            key = (s[0] - s[1], -s[2])
            if best is None or key > best:
                best, last = key, i
                torch.save(model.state_dict(), dest)
            if i % 50 == 0:
                print(i, s, "best", last, flush=True)
            if i - last >= 150:
                break
    print("candidate", last, best, checksum(dest))


@torch.inference_mode()
def check():
    prepare()
    a = actuator()
    m = Boundary()
    m.load_state_dict(torch.load(MODELS / "u55.pt", weights_only=True))
    a.attention.propose = Margin(a.attention.propose, m)
    edge = []
    for frames, labels in groups():
        edge.append(predict(a, frames, labels))
        if not len(edge) % 24:
            print("edge", 2 * len(edge), flush=True)
    d = torch.cat(edge)[:, -1]
    result = score(d)
    passed = result[0] <= 28 and result[1] <= 18
    print("edge", result, "passed", passed, flush=True)
    np.save(DATA / "u55.npy", d.numpy())
    if not passed:
        return
    neighbors = []
    t = torch.tensor(np.load(NEIGHBORS / "labels.npy"), dtype=torch.float32)
    for i in range(0, len(t), 32):
        frames = torch.from_numpy(
            np.load(NEIGHBORS / f"views-{i:03}.npy", mmap_mode="c")
        )
        for j in range(0, len(frames), 2):
            neighbors.append(predict(a, frames[j : j + 2], t[i + j : i + j + 2]))
        print("neighbors", i + 32, flush=True)
    scores = score(torch.cat(neighbors)[t[..., 5] == 0])
    print("neighbors", scores, "passed", scores[0] <= 21 and scores[1] <= 3)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["extract", "train", "check"])
    {"extract": extract, "train": train, "check": check}[parser.parse_args().job]()
