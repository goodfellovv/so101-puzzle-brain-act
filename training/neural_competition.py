"""Supervise the actual sparse attention over patches competing across the table."""

import torch
from torch.nn import functional as F

from brain_act.neural import load
from training.neural_readout import C
from training.neural_top import collect, measure


@torch.no_grad()
def proposals(m, x, y):
    crops = []
    scores = []
    distances = []
    grid = (
        torch.stack(
            torch.meshgrid(torch.arange(34), torch.arange(34), indexing="xy"), -1
        ).reshape(-1, 2)
        * 4
        + 13.5
    )
    for images, labels in zip(x.split(8), y.split(8), strict=True):
        a = (images.float() / 255 - 0.55) * 3
        pred = m.propose(a).flatten(2).transpose(1, 2)
        score, ix = pred[:, :, 0].topk(48, dim=-1)
        p = (
            F.avg_pool2d(a, 2)
            .unfold(2, 14, 2)
            .unfold(3, 14, 2)
            .permute(0, 2, 3, 1, 4, 5)
            .flatten(1, 2)
        )
        crop = p.gather(1, ix[:, :, None, None, None].expand(-1, -1, 3, 14, 14))
        crops.append(crop.flatten(2))
        scores.append(score)
        distances.append(torch.cdist(labels[:, :, :2], grid[ix]))
    return torch.cat(crops), torch.cat(scores), torch.cat(distances)


def train():
    torch.manual_seed(72820)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "strategy.pt")
    m = net.brain.view
    x, y = collect(m)
    base, _ = measure(m, x[640:], y[640:])
    examples = torch.cat([torch.arange(640), torch.full((18,), 736)])
    patches, scores, d = proposals(m, x[examples], y[examples])
    opt = torch.optim.AdamW(m.identify.parameters(), lr=0.00026)
    target = (-(d / 2.5).square()).softmax(-1)
    valid = d.min(2).values < 4.4
    for i in range(500):
        j = torch.randint(len(examples), (20,))
        raw = m.identify(patches[j])
        e = raw.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
        z = scores[j, None, :] + 3 * e.transpose(1, 2)
        # Discriminate across all objects, plus local classification at each site.
        dis, idx = d[j].min(1)
        local = F.nll_loss(e.flatten(0, 1), idx.flatten(), reduction="none")
        loss = (
            F.cross_entropy(z[valid[j]] * 3, target[j][valid[j]])
            + 0.6 * local[dis.flatten() < 3.8].mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 49:
            print("step", i + 1, flush=True)
            n, ok = measure(m, x[640:], y[640:])
            if n >= max(378, base + 1) and ok:
                torch.save(net.state_dict(), C + "competition.pt")
                return
    print("unchanged", base)


if __name__ == "__main__":
    train()
