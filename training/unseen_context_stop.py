"""U304. Classify table cells jointly while learning camera-consistent latent features."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from sim import CELL_CENTERS
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_quadrants import common
from training.unseen_terminal_check import choose
from training.unseen_terminal_data import LIMITS, SEED
from training.unseen_terminal_scene import scene
from training.unseen_texture import read

WEIGHT = MODELS / "u304.pt"
SOURCE = MODELS / "u223.pt"
DIGEST = "68d0a41ccf83efb799a88a0d419a19970b5812538579cb052e10709b1d48b77f"


class SquareContext(nn.Module):
    """Four exchangeable image tokens carrying the same spatial augmentation."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(25), nn.Linear(25, 12), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(72 + 1, 48), nn.SiLU(), nn.Linear(48, 24))
        self.joint = nn.Sequential(
            nn.Linear(72, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU()
        )
        self.regress = nn.Linear(24, 3)
        self.types = nn.Linear(24, 4)
        self.quality = nn.Linear(24, 1)
        nn.init.zeros_(self.quality.weight)
        nn.init.zeros_(self.quality.bias)

    def hidden(self, x, old):
        local = self.local(x[..., :150].unflatten(-1, (6, 25))).flatten(-2)
        token = self.mix(torch.cat([local, (old * 0.25).tanh()], -1))
        pooled = token.mean(1, True).expand_as(token)
        return self.joint(torch.cat([token, pooled, token - pooled], -1))

    def forward(self, x, old):
        h = self.hidden(x, old)
        return old + self.quality(h)


def auxiliary():
    raw = []
    for i in range(8 * 180):
        site, _, _, _, xy, _, yaw = scene(i, SEED, LIMITS)
        x, y = ((xy - site - CELL_CENTERS) * 500).T
        a = np.rad2deg(yaw) / 5
        raw.append(
            np.stack(
                [
                    np.stack([u, v, a], 1)
                    for u, v in ((x, -y), (-y, -x), (-x, y), (y, x))
                ],
                1,
            )
        )
    return torch.tensor(np.stack(raw), dtype=torch.float32)


@torch.no_grad()
def encode(head, key, groups):
    x, order, truth = common(key, groups)
    old = torch.cat([head(b) for b in x.split(48)])
    return x.unflatten(0, (-1, 4)), old.unflatten(0, (-1, 4)), order, truth


@torch.no_grad()
def scores(brain, batch, net=None):
    x, old, order, truth = batch
    logits = (
        old
        if net is None
        else torch.cat(
            [net(a, b) for a, b in zip(x.split(32), old.split(32), strict=True)]
        )
    )
    confidence = logits.mean(2).squeeze(-1).sigmoid()
    decision = torch.cat(
        [
            choose(brain, a, b)
            for a, b in zip(confidence.split(128), order.split(128), strict=True)
        ]
    )
    code = truth.sum(1)
    mismatch = (decision == 4) != (code == 0)
    return code[mismatch].bincount(minlength=4)


def loss(net, batch, geometry):
    x, old, _, truth = batch
    idx = torch.randint(len(x), (32,))
    y = truth[idx]
    h = net.hidden(x[idx], old[idx])
    new = (old[idx] + net.quality(h)).mean(2).squeeze(-1)
    good = y == 0
    weight = torch.tensor([1.0, 2.0, 2.0, 2.0])[y]
    delta = F.smooth_l1_loss(net.regress(h), geometry[idx], reduction="none").sum(-1)
    motion = (delta * (y != 3).unsqueeze(-1)).mean()
    cls = F.cross_entropy(
        net.types(h).mean(2).flatten(0, 1),
        y.flatten(),
        weight=torch.tensor([1.0, 3.0, 3.0, 3.0]),
    )
    pred = F.binary_cross_entropy_with_logits(new, good.float(), weight=weight)
    return pred + 0.12 * cls + 0.42 * motion


def accepted(result, base):
    return bool(
        10 * result.sum() <= 9 * base.sum()
        and result[0] <= base[0]
        and result[3] <= base[3]
        and (result[1:3] <= base[1:3] + 2).all()
    )


def brain_only():
    prepare()
    assert checksum(SOURCE) == DIGEST
    brain = load(SOURCE).brain
    brain.requires_grad_(False)
    return brain


def run():
    assert not WEIGHT.exists()
    brain = brain_only()
    torch.manual_seed(4156037)
    judge = brain.board.verify.judge
    train, dev = encode(judge, "u68", range(8)), encode(judge, "u68", range(8, 12))
    geometry = auxiliary()
    base = scores(brain, dev)
    print(
        "order: repeated after success, missed translation, rotation, wrong face",
        flush=True,
    )
    print(
        "baseline",
        base.tolist(),
        "examples",
        dev[-1].sum(1).bincount().tolist(),
        flush=True,
    )
    net = SquareContext()
    assert torch.equal(scores(brain, dev, net), base)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = int(base.sum())
    improved = 0
    for step in range(1, 501):
        net.train()
        objective = loss(net, train, geometry)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step % 25:
            continue
        net.eval()
        result = scores(brain, dev, net)
        if int(result.sum()) < best:
            best, improved = int(result.sum()), step
        print(step, result.tolist(), "best", best, improved, flush=True)
        if accepted(result, base):
            torch.save(net.state_dict(), WEIGHT)
            print("passed", True, checksum(WEIGHT), flush=True)
            return
        if step - improved >= 150:
            break
    print("passed", False, flush=True)


@torch.no_grad()
def independent(path=WEIGHT):
    brain = brain_only()
    net = SquareContext()
    net.load_state_dict(read(path))
    judge = brain.board.verify.judge
    total = []
    passed = True
    for k in ("u70", "u75"):
        batch = encode(judge, k, range(8))
        old = scores(brain, batch)
        new = scores(brain, batch, net)
        counts = batch[-1].sum(1).bincount(minlength=4)
        print(k, counts.tolist(), old.tolist(), new.tolist(), flush=True)
        passed &= bool(
            new[3] <= old[3]
            and new[0] <= old[0] + 2
            and ((new[1:3] - old[1:3]) * 100 <= counts[1:3] * 3).all()
        )
        total.append(torch.stack([old, new]))
        del batch
    summary = torch.stack(total).sum(0)
    passed &= bool(summary[1].sum() * 100 <= summary[0].sum() * 95)
    print("combined", summary.tolist(), "passed", passed, flush=True)
    for i, (x, y) in enumerate(read(DATA / "u56.pt")[2:]):
        old = torch.cat([judge(v) for v in x.split(48)])
        assert len(old) % 4 == 0
        new = torch.cat(
            [
                net(u.unflatten(0, (-1, 4)), v.unflatten(0, (-1, 4))).flatten(0, 1)
                for u, v in zip(x.split(48), old.split(48), strict=True)
            ]
        )
        classes = torch.tensor([0, 0, 1, 2, 3])[y] if i == 0 else y.clamp_max(3)
        yes = old.mean(1).squeeze(-1) > 0
        after = new.mean(1).squeeze(-1) > 0
        values = []
        for pred in (yes, after):
            values.append(classes[pred != (classes == 0)].bincount(minlength=4))
        a, b = values
        print("U56", i, classes.bincount().tolist(), a.tolist(), b.tolist(), flush=True)
        passed &= bool((b[0] - a[0]) * 100 <= (classes == 0).sum() and b[3] <= a[3])
    print("all checks passed", passed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--independent", action="store_true")
    if p.parse_args().independent:
        independent()
    else:
        run()
