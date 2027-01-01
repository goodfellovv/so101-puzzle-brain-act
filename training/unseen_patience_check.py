"""Out-of-distribution synthetic outcome histories with a persistent camera bias."""

from types import SimpleNamespace

import torch
from torch.nn import functional as F

from brain_act.kit import Destination
from training.kit_data import prepare
from training.unseen_destination import metrics, sample_groups
from training.unseen_patience import MODELS, create

SEED = 7073910
N = 4096


@torch.inference_mode()
def measure(net, kind, rng, *, alternate=False):
    order = torch.rand(N, 4, generator=rng).argsort(1)
    n = torch.randint(2, 5, (N, 1), generator=rng)
    mask = order < n
    blocked = (order == 1) & (kind == "blocked")
    visible = (mask.float() + torch.randn(N, 4, generator=rng) * 0.079).clamp(0, 1)
    offset = torch.randn(N, 4, generator=rng) * 0.082
    fail = torch.randint(3, (N, 4), generator=rng)
    if alternate:
        # A fresh mix of availability, heterogeneous delay and calibration biases.
        withheld = (torch.rand(N, 1, generator=rng) * n).long()
        blocked = (order == withheld) & (kind == "blocked")
        offset = (torch.rand(N, 4, generator=rng) - 0.5) * 0.27
        fail = (torch.rand(N, 4, generator=rng).square() * 3).long()
    if kind == "late":
        fail[order == 0] = 3
    if kind == "bump":
        fail.zero_()
    tries = torch.zeros_like(fail)
    present = torch.zeros_like(mask)
    active = torch.ones(N, dtype=torch.bool)
    wrong = torch.zeros_like(active)
    bumped = torch.zeros_like(active)
    preferred = (order == 0).float()
    previous = torch.zeros_like(preferred)
    h = torch.zeros(N, 4, 12)
    for _ in range(18):
        match = (
            present.float() + offset + torch.randn(N, 4, generator=rng) * 0.073
        ).clamp(0, 1)
        batch = torch.stack([match, previous, preferred, visible], -1)
        pred, h = net(batch[:, None], h)
        choice = pred[:, 0].argmax(1)
        request = F.one_hot(choice, 5)[:, :4].bool() & active[:, None]
        wrong |= (request & ~mask).any(1)
        active &= choice != 4
        tries += request.long()
        present |= request & (tries > fail) & mask & ~blocked
        if kind == "bump":
            remove = ~bumped & (present.sum(1) >= 2)
            present &= ~(remove[:, None] & (order == 0))
            bumped |= remove
        previous = request.float()
        preferred.zero_()
    settled = (~mask | blocked | present).all(-1)
    enough = (~blocked | (tries >= 2)).all(-1)
    valid = settled & enough & ~wrong & ~active
    return [int(valid.sum()), int(wrong.sum()), int(active.sum())]


@torch.inference_mode()
def site(nets):
    table = Destination(True)
    table.load_state_dict(torch.load(MODELS / "u29.pt", weights_only=True))
    data = sample_groups(SEED, N)
    results = []
    for net in nets:
        b = SimpleNamespace(outcome=net)
        actions = []
        for i in range(0, N, 64):
            actions.append(metrics(b, table, tuple(t[i : i + 64] for t in data)))
        labels = torch.cat(actions)
        results.append([int(labels[:, 1].sum()), int((labels[:, 0] < 0.05).sum())])
    print("first and vicinity", results, flush=True)
    return all(a >= b for a, b in zip(*results, strict=True))


if __name__ == "__main__":
    prepare()
    nets = [create(), create("u114")]
    passed = True
    for i, kind in enumerate(("temporary", "blocked", "bump", "late")):
        old, new = [
            measure(net, kind, torch.Generator().manual_seed(SEED + i)) for net in nets
        ]
        print(kind, "original", old, "new", new, flush=True)
        if kind != "late":
            passed &= new[1] <= 0.005 * N
            if kind == "blocked":
                passed &= new[0] >= 0.95 * N
            else:
                passed &= new[0] >= 0.98 * N and new[0] >= old[0] - 0.01 * N
    collision = site(nets)
    print("passed", passed and collision, flush=True)
