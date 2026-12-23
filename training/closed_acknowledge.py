"""Feed the brain's own attempt decision back into visual motion memory."""

import torch
from torch.nn import functional as F

from brain_act.closed import WatchingBrain
from brain_act.floating import load
from training.closed_data import OUT, prepare


def traces(n):
    t = torch.arange(112)[None, :]
    start = torch.randint(5, 24, (n, 1))
    delayed = torch.arange(n)[:, None] % 2 == 0
    span = torch.where(
        delayed, torch.randint(54, 85, (n, 1)), torch.randint(3, 19, (n, 1))
    )
    quiet = (t >= start) & (t < start + span)
    movement = (0.06 + torch.rand(n, 1) * 0.52) * (0.3 + torch.rand(n, 112) * 0.8)
    noise = torch.rand(n, 1) * 0.006 + torch.rand(n, 112) * 0.006
    noise += (torch.rand(n, 112) < 0.02) * 0.01
    x = torch.where(quiet, noise, movement + noise)
    # A reset is confirmed by the decision layer after a variable delay.
    ack = start + torch.randint(38, 51, (n, 1))
    gate = (t != ack).float()
    gate[:, 1] = 0
    y = quiet & (t >= start + torch.randint(26, 35, (n, 1))) & (t < ack)
    return torch.stack([x, gate], 2), y.long(), start[:, 0], ack[:, 0]


def fit(m):
    with torch.no_grad():
        m.encoder[0].weight[:, 0].mul_(54.0)
        m.encoder[0].weight[:, 1].mul_(2.0)
    x, _, start, ack = traces(512)
    opt = torch.optim.AdamW(m.parameters(), lr=0.019)
    for it in range(650):
        a, b, _, _ = traces(48)
        logits, _ = m(a, torch.zeros(len(a), 12))
        loss = F.cross_entropy(
            logits.transpose(1, 2), b, weight=torch.tensor([1.0, 2.2])
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if (it + 1) % 25 == 0:
            with torch.no_grad():
                logits, _ = m(x, torch.zeros(len(x), 12))
                pred = logits.argmax(-1)
                first = pred.float().argmax(-1)
                ok = (first >= start + 20) & (first < ack - 2)
                found = int(ok[::2].sum())
                false = int(pred[1::2].amax(-1).sum())
                after = torch.arange(pred.size(1))[None, :] > ack[:, None] + 2
                duplicate = int((after & pred.bool())[::2].any(-1).sum())
                print(
                    it + 1,
                    "long",
                    found,
                    "short errors",
                    false,
                    "after reset",
                    duplicate,
                    "of 256",
                    flush=True,
                )
                if found >= 254 and not false and duplicate <= 2:
                    return
    raise RuntimeError("No valid progress observer")


def train():
    prepare()
    net = load(OUT / "reliable.pt")
    brain = WatchingBrain(2)
    missing, extra = brain.load_state_dict(net.brain.state_dict(), strict=False)
    assert not extra and all(k.startswith("activity.") for k in missing)
    fit(brain.activity)
    net.brain = brain
    torch.save(net.state_dict(), OUT / "response.pt")


if __name__ == "__main__":
    train()
