"""Neural re-evaluation of inventory hypotheses with frozen top-view features."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_contrast import groups
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


class EvidenceSet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU()
        )
        self.route = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 12))
        self.judge = nn.Sequential(
            nn.Linear(27, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        nn.init.zeros_(self.judge[-1].weight)
        nn.init.zeros_(self.judge[-1].bias)

    def forward(self, signals, belief):
        z = self.encode(signals[:, :4])
        collection = z.unflatten(2, (-1, 4))
        shared = collection.mean(3, True).expand_as(collection).flatten(2, 3)
        peak = z.amax(2, True).expand_as(z)
        features = self.route(torch.cat([z, shared, peak], -1))
        visual = torch.cat([features.amax(1), features.mean(1)], -1).unflatten(
            1, (-1, 4)
        )
        p = belief.sigmoid()[..., None]
        stats = torch.cat(
            [p, p.mean(2, True).expand_as(p), (belief / 10).tanh()[..., None]], -1
        )
        return belief + self.judge(torch.cat([visual, stats], -1)).squeeze(-1)


@torch.no_grad()
def cache(head, data):
    fields, truth = data[:2]
    base = torch.cat([head.decode(t.float())[0] for t in fields.split(16)])
    return fields[:, :4].float().clone(), base, truth


@torch.no_grad()
def measure(head, resolver, control, difficult):
    def check(data):
        x, b, y = data
        pred = torch.cat(
            [resolver(a, c) for a, c in zip(x.split(64), b.split(64), strict=True)]
        )
        count = head.count(pred.sigmoid().sort(-1).values).argmax(-1)
        correct = ((pred > 0) == y.bool()).all(-1) & (count == y.sum(-1))
        return correct, y.sum(-1) == 4

    held = []
    for j, d in enumerate(control):
        yes, full = check(d)
        if j:
            yes, full = yes[:, 1:], full[:, 1:]
        held.append([int(yes.sum()), int((yes & full).sum())])
    common, full = [sum(v) for v in zip(*held, strict=True)]
    absent, retained = 0, 0
    for d, idx in difficult:
        ok, _ = check(d)
        absent += int((~ok[:, idx]).sum())
        retained += int((~ok[:, 3 - idx]).sum())
    return common, full, held[2][0], absent, retained


def fit():
    prepare()
    torch.manual_seed(82754014)
    out = MODELS / "u90.pt"
    if out.exists():
        raise FileExistsError(out)
    head = ContrastHead().eval().requires_grad_(False)
    head.load_state_dict(read(MODELS / "u20.pt"))
    calibration = EvidenceSet()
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
            if passed or i - last >= 200 or i == 800:
                break
        if i in (275, 525):
            optim.param_groups[0]["lr"] *= 0.5
        samples = []
        for data, n in zip(training, (16, 32, 28, 52), strict=True):
            ids = torch.randint(len(data[1]), (n,))
            samples.append([z[ids] for z in data])
        x, old, y = (torch.cat(t) for t in zip(*samples, strict=True))
        logits = calibration(x, old)
        size = head.count(logits.sigmoid().sort(-1).values)
        loss = F.binary_cross_entropy_with_logits(
            logits, y, pos_weight=torch.tensor(1.7)
        )
        loss = loss + 0.4 * F.cross_entropy(
            size.flatten(0, 1), y.sum(-1).long().flatten()
        )
        loss = loss + 0.00015 * (logits - old).square().mean()
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(calibration.parameters(), 2)
        optim.step()
    print("chosen", last, checksum(out), "passed", passed, flush=True)


if __name__ == "__main__":
    fit()
