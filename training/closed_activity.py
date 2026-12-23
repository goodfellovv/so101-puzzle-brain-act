"""Supervise the overhead camera's recurrent progress detector off-policy."""

import torch
from torch.nn import functional as F

from brain_act.closed import WatchingBrain
from brain_act.floating import load
from training.closed_data import OUT, prepare


def traces(n):
    index = torch.arange(80)[None, :]
    early = torch.randint(5, 22, (n, 1))
    idle = torch.arange(n)[:, None] % 2 == 0
    span = torch.where(
        idle, torch.randint(43, 58, (n, 1)), torch.randint(4, 20, (n, 1))
    )
    quiet = (index >= early) & (index < early + span)
    amplitude = 0.06 + torch.rand(n, 1) * 0.52
    moving = amplitude * (0.27 + torch.rand(n, 80) * 0.8)
    noise = torch.rand(n, 1) * 0.006 + torch.rand(n, 80) * 0.006
    # Some actuator jitter even though the hand is not making progress.
    noise += (torch.rand(n, 80) < 0.025) * 0.009
    x = torch.where(quiet, noise, moving + noise)
    y = (quiet & (index >= early + torch.randint(27, 36, (n, 1)))).long()
    return x[:, :, None], y, early[:, 0], span[:, 0]


def fit(m):
    with torch.no_grad():
        m.encoder[0].weight.mul_(42.0)
        m.encoder[0].bias.uniform_(-0.6, 0.6)
    x, _, start, span = traces(512)
    opt = torch.optim.AdamW(m.parameters(), lr=0.019)
    for i in range(600):
        a, b, _, _ = traces(64)
        logits, _ = m(a, torch.zeros(len(a), 12))
        loss = F.cross_entropy(
            logits.transpose(1, 2), b, weight=torch.tensor([1.0, 1.4])
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if (i + 1) % 25 == 0:
            with torch.no_grad():
                logits, _ = m(x, torch.zeros(len(x), 12))
                blocked = logits.argmax(-1)
                first = blocked.float().argmax(-1)
                ok = (first >= start + 20) & (first < start + span - 3)
                found = int(ok[::2].sum())
                false = int(blocked[1::2].amax(-1).sum())
                print(
                    "update",
                    i + 1,
                    "long",
                    found,
                    "short errors",
                    false,
                    "of 256 each",
                    flush=True,
                )
                if found >= 254 and not false:
                    return
    raise RuntimeError("stationary detection below target")


def train():
    prepare()
    net = load(OUT / "reliable.pt")
    brain = WatchingBrain()
    missing, extra = brain.load_state_dict(net.brain.state_dict(), strict=False)
    assert not extra and all(k.startswith("activity.") for k in missing)
    fit(brain.activity)
    net.brain = brain
    torch.save(net.state_dict(), OUT / "watch.pt")


if __name__ == "__main__":
    train()
