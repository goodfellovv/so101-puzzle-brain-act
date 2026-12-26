"""Window likelihood training. There is no prescribed step inside a good window."""

import torch

from brain_act.closed import Opportunity
from training.closed_data import OUT, prepare


def streams(b, length):
    t = torch.arange(length)[None]
    start = torch.randint(2, 17, (b, 1))
    end = torch.randint(length // 2 + 2, length - 10, (b, 1))
    returns = torch.arange(b)[:, None] % 4 != 0
    end = torch.where(returns, end, length + 1)
    resting = (t < start) | (t >= end)
    # Some traces never even leave the initial view.
    resting |= torch.arange(b)[:, None] % 8 == 0
    for _ in range(2):
        j = torch.randint(0, length, (b, 1))
        resting |= (t >= j) & (t < j + torch.randint(1, 5, (b, 1))) & (t < end - 9)
    level = resting.float()
    noise = torch.rand(b, 1) * 0.07
    level = (level + noise * torch.randn_like(level)).clamp(0, 1)
    x = torch.stack([level, torch.ones_like(level)], -1)
    return x, t >= end


def initial(b):
    return torch.stack([torch.rand(b) * 0.15 + 0.85, torch.zeros(b)], 1)[:, None]


def log_miss(m, x):
    z, _ = m(x, torch.zeros(len(x), 16))
    return z.log_softmax(-1)[:, :, 0]


@torch.no_grad()
def check(m, probe, first):
    x, good = probe
    p = log_miss(m, x).exp()
    first_ok = int((log_miss(m, first).exp() < 0.5).sum())
    early = int(((p < 0.5) & ~good).any(1).sum())
    found = int(((p < 0.5) & good).any(1).sum())
    possible = int(good.any(1).sum())
    print(
        "first",
        first_ok,
        "of",
        len(first),
        "false",
        early,
        "returns",
        found,
        "of",
        possible,
        flush=True,
    )
    return first_ok == len(first) and not early and found >= 0.99 * possible


def train():
    prepare()
    torch.manual_seed(592807)
    m = Opportunity()
    opt = torch.optim.AdamW(m.parameters(), lr=0.014)
    probe = streams(512, 160)
    first = initial(512)
    for it in range(1, 501):
        x, good = streams(64, 68)
        not_yet = log_miss(m, x)
        # Probability of waiting until the return and then emitting at least once.
        before = -(not_yet * ~good).sum(1)
        p_hit = -torch.expm1((not_yet * good).sum(1))
        launch = -torch.expm1(log_miss(m, initial(64)))
        loss = (
            before.mean()
            - torch.log(p_hit[good.any(1)] + 1e-8).mean()
            - torch.log(launch + 1e-8).mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            print("update", it, end=" ")
            if check(m, probe, first):
                torch.save(m.state_dict(), OUT / "visual-window.pt")
                return
    raise RuntimeError("opportunity criterion failed")


if __name__ == "__main__":
    train()
