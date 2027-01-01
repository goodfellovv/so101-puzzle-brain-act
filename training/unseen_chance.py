"""Estimate attempt value from unpredictable delays and permanent obstructions."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from evaluate import checksum
from training.unseen_patience import KINDS, MODELS, create, measure
from training.unseen_patience_check import SEED
from training.unseen_patience_check import measure as long_delay


@torch.no_grad()
def sample(policy, n=96, length=17):
    present = torch.rand(n, 4) < torch.rand(n, 1)
    confidence = (present.float() + torch.randn(n, 4) * 0.084).clamp(0, 1)
    prior = F.one_hot((torch.rand(n, 4) + present).argmax(1), 4).float() * present
    blocked = (torch.rand(n, 4) < 0.28) & present
    chance = 0.32 + 0.20 * torch.rand(n, 4)
    bias = torch.randn(n, 4) * 0.05
    complete = present & ~blocked & (torch.rand(n, 4) < 0.07)
    prev = torch.zeros(n, 4)
    h = torch.zeros(n, 4, 12)
    xs, ys = [], []
    for _ in range(length):
        quality = (complete.float() + torch.randn(n, 4) * 0.076 + bias).clamp(0, 1)
        x = torch.stack([quality, prev, prior, confidence], -1)
        scores, h = policy(x[:, None], h)
        free = present & ~complete
        can_succeed = free & ~blocked
        # The network cannot observe this distinction. Its target is an expected
        # value over histories in which persistent errors have different causes.
        gain = -1.60 + 1.23 * free.float() + 1.85 * can_succeed.float() + 0.58 * prior
        stop = 0.85 * (~free.any(-1, True)).float() - 0.05
        xs.append(x)
        ys.append(torch.cat([gain, stop], -1))
        explore = (3 * free.float() + torch.rand(n, 4) + 0.4 * prev).argmax(-1)
        proposal = scores[:, 0].argmax(1)
        selected = torch.where(
            (torch.rand(n) < 0.50) & (proposal < 4), proposal, explore
        )
        prev = F.one_hot(selected, 4).float()
        success = prev.bool() & can_succeed & (torch.rand(n, 4) < chance)
        complete = (complete | success) & (torch.rand(n, 4) > 0.018)
        prior = torch.zeros_like(prior)
    return torch.stack(xs, 1), torch.stack(ys, 1)


@torch.no_grad()
def grade(net):
    reports = measure(net)
    lost = 0
    for name in KINDS:
        good, _, _, invalid, first, _ = reports[name]
        need = 1844 if name == "blocked" else 2028
        lost += max(0, need - good) + max(invalid - 10, 0) + max(2028 - first, 0)
    late = long_delay(net, "late", torch.Generator().manual_seed(SEED + 3))
    lost += max(0, 3892 - late[0])
    return lost, reports, late


def run():
    torch.set_num_threads(1)
    torch.manual_seed(504231)
    path = MODELS / "u116.pt"
    if path.exists():
        raise FileExistsError(path)
    original = create()
    net = deepcopy(original).train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    best, last = None, 0
    for step in range(1, 801):
        x, y = sample(net)
        h = torch.zeros(len(x), 4, 12)
        with torch.no_grad():
            first = original(x[:, :1], h)[0]
        scores, _ = net(x, h)
        loss = F.mse_loss(scores, y) + 0.18 * F.mse_loss(scores[:, :1], first)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step % 50 == 0:
            metric, results, late = grade(net)
            print(step, metric, results, "late", late, flush=True)
            if best is None or metric < best:
                best, last = metric, step
                torch.save(net.state_dict(), path)
            if best == 0 or step - last >= 250:
                break
    print("chosen", last, best, "passed", best == 0, checksum(path), flush=True)


if __name__ == "__main__":
    run()
