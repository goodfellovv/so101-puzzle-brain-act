"""Refit the inventory head on known open-set mistakes and original supervision."""

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_contrast import groups, metric, sample
from training.unseen_foreign import outcomes
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


def difficult(model):
    batches = []
    for group in range(8):
        batch = read(DATA / f"u74-{group}.pt")
        x, y, _ = batch
        errors = outcomes(model, batch, 6).view(-1, 2)
        weight = 1 + errors[:, 0] * 10 + errors[:, 1] * 3
        idx = torch.where(errors.any(-1))[0]
        batches.append((x[idx], y[idx], weight[idx]))
    x, y, freq = [torch.cat(items) for items in zip(*batches, strict=True)]
    assert len(x) == 240
    return x, y, freq.float()


def evaluate(net, data, dev):
    a, b, c = metric(net, data)
    common = a[0] + b[0] + c[0]
    full = a[1] + b[1] + c[1]
    x = torch.cat([outcomes(net, item, 12) for item in dev])
    fp, rest = x.sum((0, 1)).tolist()
    valid = common >= 1772 and full >= 214 and c[0] >= 503
    passed = valid and fp <= 24 and rest <= 84 and fp + rest <= 98
    return (
        (common, full, c[0], fp, rest),
        (int(passed), int(valid), -fp * 2 - rest, full, common),
        passed,
    )


def run():
    prepare()
    torch.manual_seed(4805802)
    dest = MODELS / "u76.pt"
    if dest.exists():
        raise FileExistsError(dest)
    net = ContrastHead()
    net.load_state_dict(read(MODELS / "u20.pt"))
    x, y, weight = difficult(net)
    train, validation = groups(False, "u20"), groups(True, "u20")
    dev = [read(DATA / f"u72-{i}.pt") for i in range(4)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00055, weight_decay=0.005)
    best = None
    for i in range(501):
        if i % 25 == 0:
            s, key, passed = evaluate(net, validation, dev)
            if i == 0:
                assert s[:2] == (1774, 214) and s[-2:] == (32, 84)
            if best is None or key > best:
                best, last = key, i
                torch.save(net.state_dict(), dest)
            print(i, s, "best", last, "passed", passed, flush=True)
            if passed or i - last >= 175 or i == 500:
                break
        if i in (150, 300):
            opt.param_groups[0]["lr"] *= 0.5
        a, b = sample(train)
        ids = torch.multinomial(weight, 8, replacement=True)
        a, b = torch.cat([a, x[ids].float()]), torch.cat([b, y[ids]])
        logits, count = net.decode(a)
        loss = F.binary_cross_entropy_with_logits(
            logits, b, pos_weight=torch.tensor(1.7)
        )
        loss = loss + 0.55 * F.cross_entropy(
            count.flatten(0, 1), b.sum(-1).long().flatten()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.7)
        opt.step()
    print("chosen", last, checksum(dest), "passed", passed, flush=True)


if __name__ == "__main__":
    run()
