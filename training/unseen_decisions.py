"""Offline combinations of historical verifier predictions and learned brain decisions."""

import torch
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.trio_cells import references
from training.trio_reference import prints
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import cache, data


def observations(logits, labels, seed, *, synthetic=False, n=1536):
    rng = torch.Generator().manual_seed(seed)
    scores = logits.flatten().sigmoid()

    def sample(k, width):
        bank = scores[labels == k]
        return bank[torch.randint(len(bank), (n, width), generator=rng)]

    correct = sample(0, 4)
    absent = sample(4, 4)
    chosen = torch.rand(n, 4, generator=rng).argsort(1)
    first = F.one_hot(chosen[:, 0], 4).float()
    previous = F.pad(F.one_hot(chosen, 4).float(), (0, 0, 1, 0))
    preference = F.pad(first[:, None], (0, 0, 0, 4))
    occupied = previous.cumsum(1).bool()
    target = torch.randint(0, 4, (n, 1), generator=rng)
    for k in range(7 if synthetic else 5):
        placements = correct if k == 0 else correct.scatter(1, target, sample(k, 1))
        signal = torch.where(occupied, placements[:, None], absent[:, None])
        scene = torch.stack(
            [signal, previous, preference, torch.ones_like(previous)], -1
        )
        yield scene, target


@torch.inference_mode()
def measure(brain, items, seed, synthetic):
    x, y = items
    logits = torch.cat([brain.board.verify.classify(batch) for batch in x.split(48)])
    rows = []
    for z, wrong in observations(logits, y, seed, synthetic=synthetic):
        decisions = []
        for small in z.split(192):
            pred = brain.outcome(small, torch.zeros(len(small), 4, 12))[0]
            decisions.append(pred[:, -1].argmax(1))
        result = torch.cat(decisions)
        rows.append(
            [
                float((result == 4).float().mean()),
                float((result == wrong[:, 0]).float().mean()),
            ]
        )
    return rows


@torch.no_grad()
def run():
    prepare()
    dest = DATA / "u56.pt"
    brain = load(MODELS / "u22.pt").brain
    if not dest.exists():
        refs = references(torch.cat([prints(i) for i in range(3)]))
        batch = []
        for dev in [False, True]:
            for source in data(dev, refs):
                x, y = cache(brain.board.verify, source)
                batch.append((x, y.clone()))
                print(
                    "development" if dev else "training",
                    x.shape,
                    y.bincount(),
                    flush=True,
                )
        torch.save(batch, dest)
    print("features", checksum(dest), flush=True)
    scores = []
    for k, item in enumerate(torch.load(dest, weights_only=True, mmap=True)):
        s = measure(brain, item, 916751 + k, bool(k % 2))
        scores.append(s)
        print(
            k,
            "stop, select affected",
            [[round(p, 4) for p in r] for r in s],
            flush=True,
        )
    invalid = 1 - 0.5 * (scores[2][0][0] + scores[2][1][0])
    print(
        "equal center and one near boundary, missed STOP",
        invalid,
        "actionable",
        invalid > 0.03,
    )


if __name__ == "__main__":
    run()
