"""Train an inventory network from intermediate CNN and reference activations."""

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from brain_act.membership import Membership
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_consider import cache, measure
from training.unseen_contrast import groups
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


def fit():
    prepare()
    torch.manual_seed(92503016)
    out = MODELS / "u117.pt"
    if out.exists():
        raise FileExistsError(out)
    head = ContrastHead().eval().requires_grad_(False)
    head.load_state_dict(read(MODELS / "u20.pt"))
    calibration = Membership()
    target = [cache(head, d) for d in groups(True, "u20")]

    def batch(f):
        src = read(DATA / f)
        return cache(head, src), src[2]

    difficult = [batch(f"u72-{j}.pt") for j in range(4)]
    training = [cache(head, d) for d in groups(False, "u20")]
    extra = [batch(f"u74-{j}.pt")[0] for j in range(8)]
    training.append(tuple(torch.cat(v) for v in zip(*extra, strict=True)))
    optim = torch.optim.AdamW(calibration.parameters(), lr=0.004)
    last = 0
    best = None
    for i in range(801):
        if i % 25 == 0:
            s = measure(head, calibration, target, difficult)
            if i == 0:
                assert s[:2] == (1774, 214) and s[-2:] == (32, 84), s
            a, b, c, d, e = s
            passed = (
                a >= 1774
                and b >= 214
                and c >= 503
                and d <= 24
                and e <= 76
                and d + e <= 95
            )
            key = (int(passed), int(a >= 1774 and b >= 214 and c >= 503), -d - e, b, a)
            if best is None or key > best:
                last, best = i, key
                torch.save(calibration.state_dict(), out)
            print(i, s, "best", last, "passed", passed, flush=True)
            if passed or i - last >= 225 or i == 800:
                break
        if i in (275, 525):
            optim.param_groups[0]["lr"] *= 0.5
        samples = []
        for data, n in zip(training, (16, 32, 28, 52), strict=True):
            ids = torch.randint(len(data[1]), (n,))
            samples.append([z[ids] for z in data])
        x, old, y = (torch.cat(t) for t in zip(*samples, strict=True))
        logits, counts = calibration.estimate(x, old)
        size = head.count(logits.sigmoid().sort(-1).values)
        loss = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=torch.tensor(1.7)
        )
        loss = loss + 0.4 * F.cross_entropy(
            size.flatten(0, 1), y.sum(-1).long().flatten()
        )
        loss = loss + F.cross_entropy(counts.flatten(0, 1), y.sum(-1).long().flatten())
        loss = loss + 0.00015 * (logits - old).square().mean()
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(calibration.parameters(), 2)
        optim.step()
    print("chosen", last, checksum(out), "passed", passed, flush=True)


if __name__ == "__main__":
    fit()
