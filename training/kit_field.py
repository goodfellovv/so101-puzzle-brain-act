"""Dense supervision of the complete search field. Uses only K01 training scenes."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.kit_refine import fit_inventory, inventory_score
from training.neural_priority import SITES


def objective(pred, labels):
    # The binary supervision includes empty table, arm, and print outside cubes.
    true = labels[:, :, :2]
    d = (true[:, None] - SITES[:, None]) / 0.002
    sq, nearest = d.square().sum(-1).min(-1)
    delta = d.gather(2, nearest[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
    a = labels[:, :, 3].gather(1, nearest) * 4
    want = torch.cat([delta / 4, torch.stack([a.cos(), a.sin()], -1)], 2)
    score = (-sq / 9).exp()
    ce = F.binary_cross_entropy_with_logits(pred[:, :, 0], score, reduction="none")
    distance = (pred[:, :, 1:] - want).square().mul(torch.tensor([4, 4, 1, 1])).sum(-1)
    # Balance background against foreground, and mine high scoring negatives.
    hard = (1 + 6 * (pred[:, :, 0].detach().sigmoid() - score).abs()).clamp_max(6)
    return (ce * hard).sum() / score.sum() + 1.3 * distance[sq < 4.2**2].mean()


@torch.no_grad()
def evaluate(brain, data):
    val, t = data
    truth = F.one_hot(t[:, :, 4].long(), 8).amax(1).reshape(-1, 2, 4).float()
    feats = []
    correct = 0
    for z, labels in zip(val[:, 0].split(8), t.split(8), strict=True):
        _, ix, h, idn, p = brain.view.retrieve((z.float() / 255 - 0.55) * 3)
        xy = SITES[ix[:, :4]] + h[:, :4, 1:3] * 0.008
        dist = torch.cdist(
            xy, labels[:, :, :2], compute_mode="donot_use_mm_for_euclid_dist"
        )
        correct += int(
            (
                (dist.amin(2) < 0.01)
                & (p.argmax(-1) == labels[:, :, 4].long().gather(1, dist.argmin(2)))
            ).sum()
        )
        feats.append(brain.inventory.signals(h, idn))
    print("first four IDs", correct, end=" ")
    score, gate = inventory_score(brain.inventory, (torch.cat(feats), truth))
    return (*score, correct), gate


def fit():
    prepare()
    torch.manual_seed(3190827)
    model = load(OUT / "k10.pt")
    brain = model.brain
    view = brain.view
    data = dataset("dev")
    raw, y = dataset("train")
    m = view.propose
    opt = torch.optim.AdamW(m.parameters(), lr=0.00043)
    best, _ = evaluate(brain, data)
    saved = deepcopy(m.state_dict())
    last = 0
    for it in range(1, 601):
        ids = torch.randint(len(y), (10,))
        rgb = raw[ids, 0].float() / 255
        rgb = rgb * (1 + torch.randn(len(rgb), 3, 1, 1) * 0.025)
        pred = m((rgb - 0.55) * 3).flatten(2).transpose(1, 2)
        loss = objective(pred, y[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it in (250, 450):
            opt.param_groups[0]["lr"] *= 0.5
        if it % 50 == 0:
            print("step", it, end=" ")
            score, done = evaluate(brain, data)
            if score > best or done:
                last, best, saved = it, score, deepcopy(m.state_dict())
                torch.save(saved, OUT / "k17-proposals.pt")
            if done or it - last >= 150:
                break
    m.load_state_dict(saved)
    # Compare K15 keys and the original visual memory without training on validation.
    original = deepcopy(view.appearance.state_dict())
    candidate = torch.load(OUT / "candidate-view-0.pt", weights_only=True)
    view.appearance.load_state_dict(
        {
            k.removeprefix("appearance."): v
            for k, v in candidate.items()
            if k.startswith("appearance.")
        }
    )
    other, done = evaluate(brain, data)
    if other < best and not done:
        view.appearance.load_state_dict(original)
    done = fit_inventory(brain)
    print("gate", done, flush=True)
    torch.save(brain.state_dict(), OUT / "candidate-brain.pt")
    if done:
        torch.save(model.state_dict(), OUT / "k17.pt")


if __name__ == "__main__":
    fit()
