"""Train a single inventory classifier from colour and texture logits."""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from contrast_policy import ContrastHead
from training.unseen_pairs import DATA, read

MODELS = Path("checkpoints/unseen")


def groups(dev, key="u18"):
    split = "dev" if dev else "train"
    data = []
    for group, n in zip(
        ("trio-", "", "blind-"), ((2, 4, 4) if dev else (6, 8, 8)), strict=True
    ):
        tensors = [read(DATA / f"{key}-{group}{split}-{j}.pt") for j in range(n)]
        data.append(tuple(torch.cat(v) for v in zip(*tensors, strict=True)))
    return data


def sample(data):
    batches = []
    for (x, y), n in zip(data, (24, 32, 28), strict=True):
        idx = torch.randint(len(y), (n,))
        batches.append((x[idx], y[idx]))
    visual, target = (torch.cat(v) for v in zip(*batches, strict=True))
    return visual.float(), target


@torch.no_grad()
def metric(m, datasets):
    results = []
    for group, (x, y) in enumerate(datasets):
        fresh = [m.decode(s.float()) for s in x.split(16)]
        p, n = (torch.cat(v) for v in zip(*fresh, strict=True))
        good = ((p > 0) == y.bool()).all(-1) & (n.argmax(-1) == y.sum(-1))
        if group:
            y, good = y[:, 1:], good[:, 1:]
        full = y.sum(-1) == 4
        results.append(
            (int(good.sum()), int(good[full].sum()), int(good.numel()), int(full.sum()))
        )
    return results


def train():
    torch.manual_seed(596478)
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = ContrastHead()
    state = read(MODELS / "u13.pt")
    state["vote.0.weight"] = F.pad(state["vote.0.weight"], (0, 10))
    m.load_state_dict(state)
    validation = groups(True)
    training = groups(False)
    dest = MODELS / "u18.pt"
    if dest.exists():
        raise FileExistsError(dest)
    print("U13 + structural features", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0016)
    best, last = None, 0
    for i in range(601):
        if i % 25 == 0:
            scores = metric(m, validation)
            total = sum(x[0] for x in scores)
            full = sum(x[1] for x in scores)
            if i == 0:
                baseline = (total, full)
            gain, more = total - baseline[0], full - baseline[1]
            passed = gain >= 8 and more >= 0 and scores[2][0] >= 0.97 * scores[2][2]
            key = (int(passed), gain + more * 2)
            print(i, scores, "gain", gain, more, "pass", passed, flush=True)
            if best is None or key > best:
                last, best = i, key
                torch.save(m.state_dict(), dest)
            if (
                i - last >= 150
                or i >= 600
                or (passed and all(r[0] >= 0.985 * r[2] for r in scores))
            ):
                break
        if i in (200, 400):
            opt.param_groups[0]["lr"] *= 0.45
        x, y = sample(training)
        pred, n = m.decode(x)
        present = F.binary_cross_entropy_with_logits(
            pred, y, pos_weight=torch.tensor(1.7)
        )
        counts = F.cross_entropy(n.flatten(0, 1), y.sum(-1).long().flatten())
        loss = present + 0.55 * counts
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
    print("chosen", last, best, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    train()
