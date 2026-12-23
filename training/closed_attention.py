"""Distil neural observation/continuation decisions into a compact recurrent query."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import RecurrentAttention
from brain_act.floating import load
from training.closed_data import DATA, OUT, prepare


def size(net):
    return sum(p.numel() for p in net.parameters())


def train_queries(original):
    n = original.width
    m = RecurrentAttention(n)
    for name in ["scales", "attend", "observe", "progress"]:
        layer = getattr(m, name)
        layer.load_state_dict(getattr(original, name).state_dict())
        layer.requires_grad_(False)
    with torch.no_grad():
        m.values.weight.normal_(0, 0.36)
        perm = torch.eye(n)
        flags = original.tags(perm).long()
        labels = torch.cat([torch.arange(n), original.next(perm).argmax(1)])
        starts = original.start(torch.eye(10)).argmax(1)
        u = flags[:, 2]
        v = flags[:, 1]
        reset = torch.cat([u * 0, u, torch.ones(2, dtype=torch.long)])
        capture = torch.cat([v * 0, v, torch.zeros(2, dtype=torch.long)])
        mov = torch.eye(2).repeat_interleave(n, 0)
        data = torch.cat([mov, torch.eye(2)])
    opt = torch.optim.AdamW(m.parameters(), lr=0.025, weight_decay=0.0001)
    for i in range(600):
        h = m.values.weight.T
        both = h.repeat(2, 1)
        read = m.gru(mov, both)
        nxt = m.score(read)
        start = m.score(m.init(torch.eye(10)))
        early = m.summary(h)
        signals = torch.cat([F.pad(both, (0, 0, 0, 2)), data], 1)
        a, b = m.report(signals).split(2, 1)
        weights = torch.tensor([1.0, 40.0])
        outputs = (nxt, start, early, a, b)
        target = (labels, starts, flags[:, 0], reset, capture)
        loss = sum(
            F.cross_entropy(y, t, weight=weights if y.size(1) == 2 else None)
            for y, t in zip(outputs, target, strict=True)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i + 1) % 10 == 0:
            with torch.no_grad():
                misses = [
                    int((y.argmax(1) != t).sum())
                    for y, t in zip(outputs, target, strict=True)
                ]
                gap = min(
                    (y.topk(2).values[:, 0] - y.topk(2).values[:, 1]).amin().item()
                    for y in outputs[:2]
                )
                if (i + 1) % 50 == 0 or not sum(misses):
                    print(
                        "updates", i + 1, "errors", misses, "min margin", round(gap, 4)
                    )
                if not sum(misses) and gap > 0.95:
                    m.score.weight.mul_(32)
                    m.score.bias.mul_(32)
                    return m.eval()
    raise RuntimeError("query generalisation failed")


@torch.no_grad()
def check(act, model):
    old = act.servo
    n = old.width
    root = Path("outputs/closed")
    paths = [
        p
        for name in [
            "motor-pick-403271",
            "feedback-pick-705884",
            "feedback-flip-711345",
            "feedback-drop-882411",
            "recovery-drop-666591",
        ]
        for p in sorted((root / name).glob("*.npy"))
    ]
    xx = []
    for path in paths:
        x = torch.tensor(np.load(path)[:, :20]).float()
        xx.append(torch.cat([x[:-1, 13:20], x[:-1, :6], x[1:, :6]], 1))
    archive = DATA / "attention.npy"
    if xx and not archive.exists():
        np.save(archive, torch.cat(xx).numpy())
    readings = torch.from_numpy(np.load(archive))
    assert len(readings) == 8054
    mistakes = 0
    worst = 0
    for batch in readings.split(32):
        key, t, p, q = batch.split([1, 6, 6, 6], 1)
        start = F.one_hot(key.long().flatten(), n).float()
        left = old(start, t, p, q)
        right = model(model.values(start), t, p, q)
        for u, v in zip(left[1:], right[1:], strict=True):
            mistakes += int((u != v).sum())
        option = torch.eye(10)[torch.randint(10, (len(batch),))]
        u = old.select(*left[:2], option)[1]
        v = model.select(*right[:2], option)[1]
        mistakes += int((u.argmax(1) != v.argmax(1)).sum())
        latent = torch.randn(len(batch), act.decoder.factor.out_features)
        wrist = torch.randn(len(batch), 3)
        a = act.decoder(u, latent, q, wrist)[0]
        b = act.decoder(v, latent, q, wrist)[0]
        worst = max(worst, float((a - b).abs().max()))
    print(
        "checked",
        len(readings),
        "observations, mistakes",
        mistakes,
        "maximum action error",
        worst,
    )
    print("parameters", size(old), size(model), "history", n, model.width)
    assert not mistakes and worst < 1.0e-4 and size(model) < size(old)


def run():
    prepare()
    net = load(OUT / "policy-recovery.pt")
    m = train_queries(net.act.servo)
    check(net.act, m)
    net.act.servo = m
    torch.save(net.state_dict(), OUT / "recurrent.pt")


if __name__ == "__main__":
    run()
