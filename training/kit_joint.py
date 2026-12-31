"""Joint contextual confidence after occlusion calibration, evaluated with the K20 ACT."""

import torch
from torch.nn import functional as F

from brain_act.catalogue import ContextInventory, VisibleAttention
from brain_act.kit import load
from training.kit_data import OUT, prepare
from training.kit_occluded_fit import calibration_set
from training.kit_refine import inventory_score, signals


def candidate(brain_tag):
    net = load(OUT / "k10.pt")
    net.brain.view.appearance = VisibleAttention()
    net.brain.load_state_dict(
        torch.load(OUT / f"{brain_tag}-brain.pt", weights_only=True)
    )
    net.act.attention.appearance = VisibleAttention()
    net.act.attention.load_state_dict(
        torch.load(OUT / "wrist-k20.pt", weights_only=True)
    )
    return net


def fit():
    prepare()
    torch.manual_seed(747531)
    net = candidate("k21")
    b = net.brain
    x, y = calibration_set(b)
    dev = signals(b, "dev")
    m = ContextInventory()
    m.load_state_dict(b.inventory.state_dict(), strict=False)
    m.consensus[-1].weight.data.zero_()
    m.consensus[-1].bias.data.zero_()
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    best, done = inventory_score(m, dev)
    last = 0
    for it in range(1, 601):
        ids = torch.randint(len(y), (64,))
        choices = y[ids]
        scores, count = m.decode(x[ids])
        loss = F.binary_cross_entropy_with_logits(
            scores, choices, pos_weight=torch.tensor(1.7)
        )
        loss += 0.55 * F.cross_entropy(
            count.flatten(0, 1), choices.sum(-1).long().flatten()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            print("joint", it, end=" ")
            score, done = inventory_score(m, dev)
            if score > best or done:
                best, last = score, it
                torch.save(m.state_dict(), OUT / "k22-inventory.pt")
            if done or it - last >= 200:
                break
    print("gate", done, flush=True)
    if done:
        b.inventory = m
        torch.save(net.state_dict(), OUT / "k22.pt")


if __name__ == "__main__":
    fit()
