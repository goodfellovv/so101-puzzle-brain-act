"""Fit pixel reliability on clean training fragments and simulated occlusion."""

import torch
from torch.nn import functional as F

from brain_act.catalogue import VisibleAttention
from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.kit_field import evaluate
from training.kit_refine import fit_inventory


@torch.no_grad()
def visible_pixels():
    x, y = dataset("train")
    colors = []
    for z, b in zip(x.split(32), y.split(32), strict=True):
        centers = (b[:, :, :2] - torch.tensor([0.02, -0.16])) / 0.002
        grid = (centers[:, :, None] + torch.rand(len(z), 4, 40, 2) * 16 - 8 - 79.5) / 80
        samples = F.grid_sample(z[:, 0].float() / 255, grid, align_corners=False)
        colors.append(
            samples.transpose(1, 2)[b[:, :, 0] > 0.12].transpose(1, 2).flatten(0, 1)
        )
    return torch.cat(colors)


def teach(m):
    pos = visible_pixels()
    opt = torch.optim.AdamW(m.parameters(), lr=0.025)
    for it in range(1, 301):
        seen = pos[torch.randint(len(pos), (384,))]
        shade = 0.015 + 0.145 * torch.rand(384, 1)
        hidden = (shade + 0.011 * torch.randn_like(seen)).clamp(0, 1)
        raw = torch.cat([seen, hidden])
        labels = torch.cat([torch.ones(len(seen)), torch.zeros(len(hidden))])
        logits = m((raw - 0.55) * 3)[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            accuracy = float(((logits > 0) == labels.bool()).float().mean())
            print("occlusion", it, round(accuracy, 4), flush=True)
            if accuracy >= 0.995:
                break


def main():
    prepare()
    torch.manual_seed(481708)
    net = load(OUT / "k10.pt")
    brain = net.brain
    brain.load_state_dict(torch.load(OUT / "candidate-brain.pt", weights_only=True))
    m = VisibleAttention()
    m.load_state_dict(brain.view.appearance.state_dict(), strict=False)
    teach(m.visible)
    brain.view.appearance = m
    dev = dataset("dev")
    _, done = evaluate(brain, dev)
    if not done:
        # The original keys retain more colour information when examples are partly hidden.
        m.keys.data.copy_(load(OUT / "k10.pt").brain.view.appearance.keys)
        _, done = evaluate(brain, dev)
    if not done:
        done = fit_inventory(brain)
    print("gate", done, flush=True)
    torch.save(brain.state_dict(), OUT / "k19-brain.pt")
    if done:
        torch.save(net.state_dict(), OUT / "k19.pt")


if __name__ == "__main__":
    main()
