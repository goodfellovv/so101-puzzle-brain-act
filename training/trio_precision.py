"""Refine grasp estimates without changing the ACT action decoder or appearance keys."""

import torch
from torch.nn import functional as F

from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.kit_local import examples
from training.kit_precision import own_loss
from training.trio_transfer import pose


def score(view, data):
    new, old = [pose(view, x[:, 1], y) for x, y in data]
    bad, large, _ = new[2]
    base = sum(v[1] for v in old)
    excess = (
        max(0, bad - 19)
        + 4 * max(0, large - 6)
        + sum(max(0, v[0] - 15) for v in old)
        + 4 * max(0, base - 3)
    )
    total = sum(v[0] + 3 * v[1] for v in new + old)
    print("trio", new, "original", old[:2], "excess", excess, flush=True)
    return (excess, total)


def main():
    prepare()
    torch.manual_seed(830892)
    new, old = dataset("trio-train"), dataset("train")
    dev = dataset("trio-dev"), dataset("dev")
    view = load(OUT / "k36.pt").act.attention
    opt = torch.optim.AdamW(view.propose.parameters(), lr=0.00027)
    best = score(view, dev)
    last = 0
    for it in range(1, 1051):
        a, t = new if it % 2 else old
        x, r, target = examples(a[:, 1], t)
        pred = view.propose(x).flatten(1)
        err = (pred[:, 1:] - target).square().mul(torch.tensor([4, 4, 1, 1])).sum(-1)
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], (-r.square() / 9).exp())
        loss += (err * (r < 4.2)).mean()
        if it % 3 == 0:
            ids = torch.randint(len(t), (6,))
            loss += 0.6 * own_loss(view, a[ids, 1], t[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(view.propose.parameters(), 1.5)
        opt.step()
        if it in (450, 750):
            opt.param_groups[0]["lr"] *= 0.5
        if it % 150 == 0:
            print("step", it, end=" ", flush=True)
            result = score(view, dev)
            if result < best:
                best, last = result, it
                torch.save(view.propose.state_dict(), OUT / "k39-wrist.pt")
            if best[0] == 0 or it - last >= 300:
                break
    print("best", last, best, "gate", best[0] == 0, flush=True)


if __name__ == "__main__":
    main()
