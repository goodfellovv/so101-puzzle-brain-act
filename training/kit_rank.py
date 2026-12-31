"""Supervised wrist evidence reliability, with selection by grasp accuracy."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.catalogue import Inventory
from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.kit_foreign_hand import DATA, capture, errors
from training.neural_priority import SITES


class Evidence(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def forward(self, signals):
        return super().forward(signals).squeeze(-1).transpose(1, 2)

    def combine(self, attention, signals):
        prior = attention.clamp_min(1e-32).log()
        return (prior + 4 * F.logsigmoid(self(signals))).softmax(-1)


@torch.no_grad()
def proposals(model, images, labels):
    a, ix, h, v = capture(model, images)
    s = Inventory.signals(h, v)
    ids = labels[:, :, 4].long()
    xy = SITES[ix] + h[:, :, 1:3] * 0.008
    dist = torch.cdist(
        labels[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist"
    )
    nearest = ids.gather(1, dist.argmin(1))
    valid = (nearest >= 0) & (dist.amin(1) < 0.008)
    belongs = F.one_hot(nearest.clamp_min(0), 8) * valid[:, :, None]
    return a, ix, h, s, labels, belongs.transpose(1, 2).float()


@torch.no_grad()
def assess(m, dev, novel):
    stats = []
    for a, ix, h, s, y, _ in [dev, novel]:
        att = m.combine(a, s) if m is not None else a
        stats.append(errors(att, ix, h, y))
    (seen, gross), (unseen, mistakes) = stats
    print(
        "known incl gross",
        seen,
        gross,
        "novel incl gross",
        unseen,
        mistakes,
        flush=True,
    )
    miss = (
        max(0, seen[0] - 6)
        + max(0, seen[1] - 10)
        + 3 * max(0, gross - 3)
        + max(0, sum(unseen) - 10)
        + 3 * max(0, mistakes - 3)
    )
    return (miss, gross + mistakes, sum(seen) + sum(unseen)), miss == 0


def fit():
    prepare()
    torch.manual_seed(742805)
    net = load(OUT / "k30.pt")
    view = net.act.attention
    x, y, a, b = torch.load(DATA, weights_only=True)
    image, label = dataset("dev")
    held = (proposals(view, image[:, 1], label[:, :, :5]), proposals(view, a, b))
    best, done = assess(None, *held)
    if done:
        print("No demonstrated wrist-selection issue")
        return
    image, label = dataset("train")
    train = proposals(view, image[:384, 1], label[:384, :, :5])
    extra = proposals(view, x, y)
    prior, _, _, inputs, _, target = (
        torch.cat(v) for v in zip(train, extra, strict=True)
    )
    m = Evidence()
    opt = torch.optim.AdamW(m.parameters(), lr=0.008)
    last = 0
    chosen = None
    for it in range(1, 601):
        idx = torch.randint(len(inputs), (64,))
        s, truth = inputs[idx], target[idx]
        correct = m(s)
        loss = F.binary_cross_entropy_with_logits(
            correct, truth, pos_weight=torch.tensor(5.0)
        )
        votes = m.combine(prior[idx], s)
        mass = (votes * truth).sum(-1)
        loss -= 0.4 * mass[truth.any(-1)].clamp_min(1e-18).log().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            print("update", it, end=" ")
            score, done = assess(m, *held)
            if score < best or done:
                best, last = score, it
                chosen = deepcopy(m.state_dict())
                torch.save(chosen, OUT / "k34-evidence.pt")
            if done or it - last >= 150:
                break
    print("gate", done, "best", last, flush=True)
    if done:
        view.evidence = m
        torch.save(net.state_dict(), OUT / "k34.pt")


if __name__ == "__main__":
    fit()
