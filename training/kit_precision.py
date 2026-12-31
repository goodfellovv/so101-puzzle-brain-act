"""Refine attended grasp poses on student proposals, including partially built scenes."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.kit_local import examples
from training.neural_priority import SITES


@torch.no_grad()
def measure(m, images, labels):
    errors = []
    for z, y in zip(images.split(8), labels.split(8), strict=True):
        att, ix, h, _, _ = m.retrieve((z.float() / 255 - 0.55) * 3)
        responses = torch.cat([SITES[ix] + h[:, :, 1:3] * 0.008, h[:, :, 3:]], -1)
        true = y[:, :, 4].long()
        out = (att @ responses).gather(1, true[:, :, None].expand(-1, -1, 4))
        dist = (out[:, :, :2] - y[:, :, :2]).norm(dim=-1) * 1000
        angle = (
            (torch.atan2(out[:, :, 3], out[:, :, 2]) - 4 * y[:, :, 3])
            .cos()
            .clamp(-1, 1)
            .acos()
            * 45
            / torch.pi
        )
        errors.append(torch.stack([dist, angle], -1))
    errors = torch.cat(errors)
    dist, angle = errors.unbind(-1)
    group = labels[:, :, 4].long() // 4
    bad = (dist >= 3) | (angle >= 10)
    mistakes = [int((bad & (group == k)).sum()) for k in (0, 1)]
    large = int((dist > 10).sum())
    score = (int(bad.sum()) + 3 * large, large, max(mistakes), float(dist.median()))
    print(
        "wrong poses", mistakes, ">10", large, "p50 mm", round(score[-1], 3), flush=True
    )
    return score, mistakes[0] <= 6 and mistakes[1] <= 10 and large <= 3


def own_loss(view, source, y):
    # Train on the specific candidates that currently win wrist attention.
    rgb = (source.float() / 255 - 0.55) * 3
    with torch.no_grad():
        att, ix, _, _, _ = view.retrieve(rgb)
        obj = y[:, :, 4].long()
        weights = att.gather(1, obj[:, :, None].expand(-1, -1, att.size(-1)))
        chosen = ix.gather(1, weights.argmax(-1))
        key = SITES[chosen]
        near = ((key - y[:, :, :2]).norm(dim=-1) < 0.0085).float()
        yaw = y[:, :, 3] * 4
        targets = torch.cat(
            [(y[:, :, :2] - key) / 0.008, torch.stack([yaw.cos(), yaw.sin()], -1)], -1
        )
    pred = (
        view.propose(rgb)
        .flatten(2)
        .transpose(1, 2)
        .gather(1, chosen[:, :, None].expand(-1, -1, 5))
    )
    delta = pred[:, :, 1:] - targets
    err = delta.square().mul(torch.tensor([5, 5, 0.65, 0.65])).sum(-1)
    weight = (1 + err.detach().mul(4).clamp_max(3)) * near
    return (err * weight).sum() / weight.sum().clamp_min(1)


def main():
    prepare()
    torch.manual_seed(900436)
    raw, y = dataset("train")
    dev, t = dataset("dev")
    net = load(OUT / "k10.pt")
    view = net.act.attention
    if (OUT / "candidate-view-1.pt").exists():
        view.load_state_dict(torch.load(OUT / "candidate-view-1.pt", weights_only=True))
    best, done = measure(view, dev[:, 1], t)
    saved = deepcopy(view.state_dict())
    last = 0
    opt = torch.optim.AdamW(view.propose.parameters(), lr=0.00022)
    for it in range(1, 751):
        if done:
            break
        x, r, target = examples(raw[:, 1], y)
        pred = view.propose(x).flatten(1)
        err = (pred[:, 1:] - target).square().mul(torch.tensor([4, 4, 1, 1])).sum(-1)
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], (-r.square() / 9).exp())
        loss += (err * (r < 4.2)).mean()
        if it % 3 == 0:
            ids = torch.randint(len(y), (6,))
            loss += 0.55 * own_loss(view, raw[ids, 1], y[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(view.propose.parameters(), 1.5)
        opt.step()
        if it in (250, 500):
            opt.param_groups[0]["lr"] *= 0.5
        if it % 100 == 0 or it == 750:
            print("update", it, end=" ")
            score, done = measure(view, dev[:, 1], t)
            if score < best or done:
                best, last, saved = score, it, deepcopy(view.state_dict())
                torch.save(saved, OUT / "k16-proposals.pt")
            if it - last >= 300:
                break
    view.load_state_dict(saved)
    _, done = measure(view, dev[:, 1], t)
    print("gate", done)
    torch.save(saved, OUT / "candidate-k16.pt")
    if done:
        torch.save(saved, OUT / "wrist-k16.pt")


if __name__ == "__main__":
    main()
