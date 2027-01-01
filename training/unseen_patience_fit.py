"""Train the goal value GRU on missed, blocked and recovered attempts."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from evaluate import checksum
from training.unseen_patience import KINDS, MODELS, create, measure


@torch.no_grad()
def examples(policy, n=96, length=13):
    # These are labels for training only. The policy sees four scalar features.
    present = torch.rand(n, 4) < torch.rand(n, 1)
    visible = (present.float() + torch.randn(n, 4) * 0.065).clamp(0, 1)
    preferred = F.one_hot((torch.rand(n, 4) + present).argmax(1), 4).float() * present
    blocked = (torch.rand(n, 4) < 0.34) & present
    done = present & ~blocked & (torch.rand(n, 4) < 0.08)
    previous = torch.zeros(n, 4)
    failures = torch.zeros(n, 4)
    h = torch.zeros(n, 4, 12)
    xs, ys = [], []
    for _ in range(length):
        quality = (done.float() + torch.randn(n, 4) * 0.105).clamp(0, 1)
        x = torch.stack([quality, previous, preferred, visible], -1)
        logits, h = policy(x[:, None], h)
        free = present & ~done
        exhausted = failures >= 3
        useful = free & ~exhausted
        target = 0.82 - failures.clamp_max(3) * 0.23 + preferred * 0.52
        target = torch.where(useful, target, torch.where(free, -1.25, -1.74))
        stop = 1.65 * ~useful.any(1, True) - 0.8
        xs.append(x)
        ys.append(torch.cat([target, stop], 1))
        explore = (
            3 * useful.float() + 1.2 * free + 0.22 * previous + torch.rand(n, 4)
        ).argmax(-1)
        predicted = logits[:, 0].argmax(1)
        selected = torch.where(
            (torch.rand(n) < 0.60) & (predicted < 4), predicted, explore
        )
        attempt = F.one_hot(selected, 4).bool()
        success = free & ~blocked & (torch.rand(n, 4) < 0.66)
        done = (done | (success & attempt)) & (torch.rand(n, 4) > 0.019)
        failures = (failures + (attempt & free).float()) * (~done)
        previous = attempt.float()
        preferred = torch.zeros_like(previous)
    return torch.stack(xs, 1), torch.stack(ys, 1)


def grade(results):
    score = 0
    for name in KINDS:
        correct, _, _, invalid, first, _ = results[name]
        need = 1844 if name == "blocked" else 2038
        score += max(need - correct, 0) + max(invalid - 2, 0) * 5 + max(2028 - first, 0)
    return score


def run():
    torch.set_num_threads(1)
    torch.manual_seed(2401383)
    path = MODELS / "u114.pt"
    if path.exists():
        raise FileExistsError(path)
    base = create()
    net = deepcopy(base).train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.005)
    best, last = None, 0
    for i in range(1, 601):
        x, y = examples(net)
        h = torch.zeros(len(x), 4, 12)
        with torch.no_grad():
            initial = base(x[:, :1], h)[0]
        out, _ = net(x, h)
        loss = F.mse_loss(out, y) + 0.08 * F.mse_loss(out[:, :1], initial)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        optimizer.step()
        if i % 40 == 0:
            metrics = measure(net)
            result = grade(metrics)
            print(i, result, metrics, flush=True)
            if best is None or result < best:
                best, last = result, i
                torch.save(net.state_dict(), path)
            if best == 0 or i - last >= 200:
                break
    print("chosen", last, best, "passed", best == 0, checksum(path), flush=True)


if __name__ == "__main__":
    run()
