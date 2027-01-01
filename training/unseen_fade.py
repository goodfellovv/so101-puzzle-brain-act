"""Simulate weak printed-face evidence in offline neural features, train an MLP."""

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_contrast import MODELS, groups, metric, read, sample


def faded(x, y, rng, dev):
    # A virtual print mismatch affects all glimpses of a single fragment.
    b = len(x)
    cost = torch.rand(b, 2, generator=rng)
    weights = y.flatten(1) + 1.0e-5
    choice = torch.multinomial(weights, 1, generator=rng)
    affected = torch.zeros_like(weights).scatter_(1, choice, 1)[:, None]
    if dev:
        amount = 0.42 + 0.36 * cost
    else:
        amount = cost * 0.9
        mask = torch.randint(0, 5, (b, 1), generator=rng)
        amount = amount * ((mask >= 2) & (mask != 2 + torch.arange(2)))
    out = x.clone()
    shifts = []
    for channel, start in enumerate((0, 6)):
        loss = amount[:, channel, None, None] * affected
        score = x[..., start + 2] - loss
        relative = score - score.amax(-1, True)
        prob = (10 * relative).softmax(-1)
        out[..., start] = prob
        out[..., start + 1] = relative
        out[..., start + 2] = score
        out[..., start + 4] = prob * (3 * x[..., start + 3]).sigmoid()
        shifts.append(loss)
    out[..., -1] = x[..., -1] - shifts[0] + shifts[1]
    return out


def evaluate(model, validation, weak):
    clean = metric(model, validation)
    full = sum(r[1] for r in clean)
    total = sum(r[0] for r in clean)
    former = sum(r[2] - r[0] for r in metric(model, weak))
    return total, full, clean[2][0], former


def train():
    prepare()
    torch.manual_seed(60171348)
    random = torch.Generator().manual_seed(96154113)
    val = torch.Generator().manual_seed(76240187)
    dest = MODELS / "u51.pt"
    if dest.exists():
        raise FileExistsError(dest)
    model = ContrastHead()
    model.load_state_dict(read(MODELS / "u20.pt"))
    validation, data = groups(True, "u20"), groups(False, "u20")
    weak = []
    for x, y in validation:
        perturbed = [
            faded(a.float(), b, val, True).half()
            for a, b in zip(x.split(32), y.split(32), strict=True)
        ]
        weak.append((torch.cat(perturbed), y))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = None
    for i in range(501):
        if i % 25 == 0:
            s = evaluate(model, validation, weak)
            if i == 0:
                base = s
                assert base[:2] == (1774, 214)
            valid = s[0] >= base[0] - 2 and s[1] >= base[1] and s[2] >= 503
            passed = valid and 0 < base[-1] and s[-1] <= 0.8 * base[-1]
            key = (int(valid), -s[-1], s[1], s[0])
            print(
                i, "clean, full, blind, faded errors", s, "passed", passed, flush=True
            )
            if best is None or key > best:
                best, last = key, i
                torch.save(model.state_dict(), dest)
            if passed or i >= 500 or i - last >= 150:
                break
        x, y = sample(data)
        logits, num = model.decode(faded(x, y, random, False))
        presence = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=torch.tensor(1.7)
        )
        count = F.cross_entropy(num.flatten(0, 1), y.sum(-1).long().flatten())
        opt.zero_grad()
        (presence + 0.55 * count).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
    print("best", last, best, checksum(dest), "passed", passed, flush=True)


if __name__ == "__main__":
    train()
