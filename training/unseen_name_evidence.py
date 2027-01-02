"""U317. Train the text/vision conflict head with artificial evidence only."""

from pathlib import Path

import torch
from torch.nn import functional as F

from brain_act.name_evidence import NameEvidence
from evaluate import checksum
from training.kit_data import prepare

WEIGHTS = Path("checkpoints/unseen/u317.pt")


def sample(rng, n, sets):
    """Return one vector per registered image after neural text recognition."""
    assert n % 4 == 0 and sets >= 4
    size = 6 * sets
    batch = torch.arange(n)
    case = batch % 4
    active = (case > 0).long() + (case > 1).long() * torch.randint(
        1, 3, (n,), generator=rng
    )
    indices = torch.rand(n, sets, generator=rng).argsort(1)
    group = indices[:, :3]
    face = torch.randint(0, 6, (n, 3), generator=rng)
    slot = group * 6 + face
    address = torch.zeros(n, size)
    address.scatter_(1, slot, (torch.arange(3) < active[:, None]).float())
    # No key, one key, one supported key in a group, or conflicting/no evidence.
    truth = torch.where((case == 1) | (case == 2), slot[:, 0], size)
    count = torch.zeros(n, sets, dtype=torch.long)
    count[batch, indices[:, -1]] = torch.randint(0, 5, (n,), generator=rng)
    count[batch, group[:, 0]] = torch.randint(0, 5, (n,), generator=rng)
    count[batch[case == 2], group[case == 2, 0]] = torch.randint(
        1, 5, (n // 4,), generator=rng
    )
    ambiguous = (case == 3) & (torch.rand(n, generator=rng) < 0.5)
    count[batch[case == 3], group[case == 3, 0]] = 0
    count[batch[ambiguous], group[ambiguous, 0]] = torch.randint(
        1, 3, (int(ambiguous.sum()),), generator=rng
    )
    count[batch[ambiguous], group[ambiguous, 1]] = torch.randint(
        1, 3, (int(ambiguous.sum()),), generator=rng
    )
    positive = torch.arange(4)[None, None, :] < count[:, :, None]
    logits = (positive.float() * 2 - 1) * (
        1 + 8 * torch.rand(n, sets, 4, generator=rng)
    )
    confidence = logits.sigmoid().repeat_interleave(6, dim=1)
    return address, confidence, truth


def report(net, held):
    def batch(x, p):
        return torch.cat(
            [net(a, b) for a, b in zip(x.split(128), p.split(128), strict=True)]
        )

    a, p, y = held
    with torch.inference_mode():
        scores = batch(a, p)
        correct = (scores.argmax(1) == y).view(-1, 4).sum(0)
        order = torch.randperm(
            a.size(1), generator=torch.Generator().manual_seed(938501)
        )
        mixed = batch(a[:, order], p[:, order])
        original = torch.cat([scores[:, order], scores[:, -1:]], 1)
        assert torch.equal(mixed.argmax(1), original.argmax(1))
        return correct.tolist()


def train():
    prepare()
    assert not WEIGHTS.exists()
    torch.manual_seed(771594)
    net = NameEvidence()
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    rng = torch.Generator().manual_seed(771594)
    dev = sample(torch.Generator().manual_seed(1125349), 2048, 18)
    best = -1
    last = 0
    for step in range(1, 601):
        sets = int(torch.randint(4, 17, (), generator=rng))
        address, vision, y = sample(rng, 128, sets)
        logits = net(address, vision)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 20:
            continue
        result = report(net, dev)
        correct = sum(result)
        print(step, "absent unique resolved conflict", result, flush=True)
        if correct > best:
            last, best = step, correct
        if all(r >= t for r, t in zip(result, [512, 512, 510, 512], strict=True)):
            torch.save(net.state_dict(), WEIGHTS)
            print("trained True", checksum(WEIGHTS), flush=True)
            return
        if step - last >= 140:
            break
    print("trained False", flush=True)


if __name__ == "__main__":
    train()
