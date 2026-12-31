"""Measure observers on every target collection in the same scene."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.catalogue import CatalogueView, Inventory
from library_scene import ROOT
from training.kit_data import OUT, dataset, prepare


@torch.no_grad()
def features(split):
    path = ROOT / f"inventory-{split}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    view = CatalogueView()
    view.load_state_dict(torch.load(OUT / "view-0.pt", weights_only=True))
    images, labels = dataset(split)
    rows = []
    for x in images[:, 0].split(8):
        _, _, h, identity, _ = view.retrieve((x.float() / 255 - 0.55) * 3)
        rows.append(Inventory.signals(h, identity))
    target = F.one_hot(labels[:, :, 4].long(), 8).amax(1).reshape(-1, 2, 4).float()
    result = torch.cat(rows), target
    torch.save(result, path)
    print(split, "entries", len(labels), flush=True)
    return result


@torch.no_grad()
def measure(m, x, y):
    logits, num = m.decode(x)
    counts = y.sum(-1)
    pred = num.argmax(-1)
    exact = ((logits > 0) == y.bool()).all(-1)
    hit = pred == counts
    a, b = float(exact.float().mean()), float(hit.float().mean())
    print(
        "lists",
        round(a, 4),
        "counts",
        round(b, 4),
        "by count",
        [(int(hit[counts == i].sum()), int((counts == i).sum())) for i in range(5)],
        flush=True,
    )
    return a, b


def main():
    prepare()
    torch.manual_seed(204578)
    dev = features("dev")
    train, y = features("train")
    m = Inventory()
    opt = torch.optim.AdamW(m.parameters(), lr=0.009)
    best, last = 0, 0
    for it in range(1, 701):
        idx = torch.randint(len(y), (48,))
        truth = y[idx]
        logit, num = m.decode(train[idx])
        loss = F.binary_cross_entropy_with_logits(logit, truth)
        loss = loss + F.cross_entropy(num.flatten(0, 1), truth.sum(-1).long().flatten())
        # All combinations of occupancies train the same readout.
        present = torch.randint(2, (128, 4)).float()
        noisy = (present + torch.randn_like(present) * 0.085).clamp(0, 1)
        loss = loss + F.cross_entropy(
            m.count(noisy.sort(-1).values), present.sum(-1).long()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            print("update", it, end=" ")
            a, b = measure(m, *dev)
            if a + b > best:
                torch.save(deepcopy(m.state_dict()), OUT / "inventory.pt")
                best, last = a + b, it
            if (a >= 0.94 and b >= 0.95) or it - last >= 200:
                break


if __name__ == "__main__":
    main()
