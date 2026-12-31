"""K66, expand only the RGB verification training distribution."""

import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT
from training.kit_data import OUT, prepare

BASE = OUT / "k62.pt"
HASH = "4d3587fa1a119f776f40429449f3781e8dc32c65150f66458d000950c94ea905"


def pairs(board, file, offset, n):
    x, y = torch.load(ROOT / f"{file}.pt", weights_only=True, mmap=True)
    ref = board.prototype.detach().transpose(0, 1)
    label = torch.arange(len(x)) % n + offset
    return torch.stack([x, ref[label]], 2).flatten(0, 1), y.flatten()


def datasets(board):
    base = pairs(board, "board", 0, 12)
    dogs = pairs(board, "dogs-board", 12, 6)
    return [
        (
            pairs(board, "k66-" + key, 0, 18),
            tuple(torch.cat([x[s], y[t]]) for x, y in zip(base, dogs, strict=True)),
        )
        for key, s, t in [
            ("train", slice(None, 3072), slice(None, 1536)),
            ("dev", slice(3072, None), slice(1536, None)),
        ]
    ]


@torch.no_grad()
def rates(board, data):
    (boundary, labels), (old, prior) = data

    def classify(x, y, groups):
        hit = torch.cat([board.compare(chunk) for chunk in x.split(64)]) > 0
        return [float(hit[mask].float().mean()) for mask in groups(y)]

    return classify(boundary, labels, lambda y: [y == i for i in range(5)]) + classify(
        old, prior, lambda y: [y == 0, y == 1, y == 2, y >= 3]
    )


def objective(measured, initial):
    _, good, bad, yaw, empty, prev, shifted, turned, wrong = measured
    shortfall = sum(
        max(0.0, x)
        for x in [
            max(0.75, initial[1] + 0.15) - good,
            bad - 0.20,
            0.94 - prev,
            shifted - 0.15,
            wrong - 0.01,
        ]
    )
    risk = -good - prev + bad + shifted + 2 * (wrong + empty) + 0.3 * (yaw + turned)
    return shortfall, risk


def save(board, path):
    state = torch.load(BASE, weights_only=True, mmap=True, map_location="cpu")
    for k, v in board.verify.state_dict().items():
        state["base"]["brain.board.verify." + k] = v
    torch.save(state, path)


def verify(path):
    orig = load(BASE).state_dict()
    new = load(path).state_dict()
    different = {k for k in orig if not torch.equal(orig[k], new[k])}
    assert orig.keys() == new.keys() and different
    assert all(k.startswith("brain.board.verify.") for k in different)
    print("changed verifier tensors", len(different), "sha256", checksum(path))


def train():
    prepare()
    assert checksum(BASE) == HASH
    dest = OUT / "k66.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(371178)
    board = load(BASE).brain.board
    train, dev = datasets(board)
    opt = torch.optim.AdamW(board.verify.parameters(), lr=0.00032)
    print("new center, edge, shift, yaw, absent / old correct, shift, yaw, wrong")
    best, last = None, 0
    for it in range(601):
        if it % 25 == 0:
            metric = rates(board, dev)
            if it == 0:
                initial = metric
            score = objective(metric, initial)
            print(
                it,
                [round(v, 4) for v in metric],
                "excess",
                round(score[0], 5),
                flush=True,
            )
            if best is None or score < best:
                best, last = score, it
                save(board, dest)
            if best[0] == 0 or it - last >= 150 or it == 600:
                break
        batch = []
        for (x, y), n, positive in zip(train, [48, 24], [1, 0], strict=True):
            ids = torch.randint(len(x), (n,))
            batch.append((x[ids], (y[ids] <= positive).float()))
        images, labels = (torch.cat(v) for v in zip(*batch, strict=True))
        score = board.compare(images)
        loss = F.binary_cross_entropy_with_logits(score, labels)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(board.verify.parameters(), 2.0)
        opt.step()
    print("best", last, "gate", best[0] == 0, flush=True)
    assert objective(rates(load(dest).brain.board, dev), initial) == best
    if last:
        verify(dest)


if __name__ == "__main__":
    train()
