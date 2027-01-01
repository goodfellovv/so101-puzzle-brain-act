"""Learn intervention value when delaying a repair makes the surrounding cells risky."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.kit_decision import check, histories
from training.unseen_grip_data import MODELS


def experiences(n, steps):
    present = torch.rand(n, 4) < torch.rand(n, 1)
    visible = (present.float() + torch.randn(n, 4) * 0.075).clamp(0, 1)
    prev = torch.zeros(n, 4)
    preferred = F.one_hot((torch.rand(n, 4) + present).argmax(1), 4).float()
    done = present & (torch.rand(n, 4) < 0.10)
    stuck = torch.rand(n, 4) < 0.04
    chance = torch.where(stuck, torch.rand(n, 4) * 0.12, 0.76 + torch.rand(n, 4) * 0.2)
    scenes, values = [], []
    for _ in range(steps):
        quality = (done.float() + 0.105 * torch.randn(n, 4)).clamp(0, 1)
        scenes.append(torch.stack([quality, prev, preferred, visible], -1))
        free = present & ~done
        complete = ~free.any(1, True)
        success = (torch.rand(n, 4) < chance) & free
        # A miss next to the assembly can damage another piece if left unattended.
        # The blocked cases have lower actual return after repeated interventions.
        fragile = (torch.rand(n, 4) < 0.65) & free & ~stuck
        exposed = (torch.rand(n, 4) < 0.68) & fragile & prev.bool()
        gain = success.float() + exposed.float() - 0.12 - 1.65 * (~free).float()
        gain += 0.55 * preferred
        values.append(torch.cat([gain, 2 * complete.float() - 1], 1))
        explore = torch.rand(n, 4) + 2 * free + prev * (torch.rand(n, 1) < 0.38)
        choice = F.one_hot(explore.argmax(1), 4)
        prev = choice.float()
        done = (done | (success & choice.bool())) & (torch.rand(n, 4) > 0.03)
        preferred = torch.zeros_like(preferred)
    return torch.stack(scenes, 1), torch.stack(values, 1)


def probes(n):
    x = torch.zeros(n, 4, 4, 4)
    x[..., 0] = (torch.randn(n, 4, 4) * 0.10).clamp(0, 1)
    available = torch.rand(n, 4) < 0.72
    available[:, 0] = True
    available[:, 2] = True
    order = torch.rand(n, 4).argsort(1)
    available = available.gather(1, order)
    chosen = (torch.rand(n, 4) + available).argmax(1)
    pref = F.one_hot(chosen, 4).float()
    x[:, 1:, :, 1] = pref[:, None]
    x[:, 0, :, 2] = pref * (0.8 + torch.rand(n, 1) * 0.2)
    x[..., 3] = (available.float() + 0.06 * torch.randn(n, 4)).clamp(0, 1)[:, None]
    settled = x[:, :2].clone()
    settled[:, 1, :, 0] = (pref + 0.10 * torch.randn(n, 4)).clamp(0, 1)
    return x, chosen, available, settled


@torch.no_grad()
def score(m, cases):
    x, chosen, available, settled = cases
    ready = F.pad(available, (0, 1))

    def predict(t):
        values = m(t, torch.zeros(len(t), 4, 12))[0]
        return values.argmax(-1)

    ans = predict(x)
    moved = predict(settled)[:, -1]
    good = ready.gather(1, ans)
    correct = [
        ans[:, 0] == chosen,
        ans[:, 1] == chosen,
        (ans[:, -1] != chosen) & good[:, -1],
        (moved != chosen) & ready.gather(1, moved[:, None])[:, 0],
    ]
    return torch.stack(correct).float().mean(-1)


def fit():
    prepare()
    dest = MODELS / "u38.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(5782059)
    base = load(MODELS / "u22.pt").brain.outcome
    validation = histories(2048, 12)
    questions = probes(4096)
    goals = torch.tensor([0.99, 0.85, 0.90, 0.99])
    print("first retry skip next", flush=True)
    net = deepcopy(base).train()
    best = None
    last = 0
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for it in range(901):
        if not it % 25:
            metrics = score(net, questions)
            print(it, metrics.numpy().round(4), end=" ", flush=True)
            valid = check(net, validation)
            deficit = (goals - metrics).clamp_min(0).sum().item()
            key = float(not valid) + deficit
            if best is None or key < best:
                best, last = key, it
                torch.save(net.state_dict(), dest)
            if best == 0 or it - last >= 250 or it == 900:
                break
        if it in (300, 600):
            opt.param_groups[0]["lr"] *= 0.55
        x, y = experiences(128, 9)
        h = torch.zeros(len(x), 4, 12)
        with torch.no_grad():
            first = base(x[:, :1], h)[0]
        output, _ = net(x, h)
        loss = F.mse_loss(output, y) + 0.16 * F.mse_loss(output[:, :1], first)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
    print("chosen", last, best, checksum(dest), "passed", best == 0, flush=True)


if __name__ == "__main__":
    fit()
