"""Cross-candidate visual classification on synthetic, disjoint training prints."""

import torch
from torch.nn import functional as F

from brain_act.comparison import Comparison
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


def load(label):
    data = read(DATA / f"{label}.pt")
    x = Comparison.signals(
        data["evidence"],
        data["fine"],
        data["heat"],
        data["prior"],
        data["prior_score"],
        data["similarity"],
    )

    def choices(key):
        value = data[key]
        return torch.cat(
            [value[:, :, :4].diagonal(dim1=1, dim2=2).unsqueeze(-1), value[:, :, 4:]],
            -1,
        )

    return x, choices("dist"), choices("dyaw"), data["free"]


def error(d, a):
    return (d >= 3) | (a >= 10)


def supervision(d, a):
    gross = d > 10
    miss = error(d, a)
    # A reliable prior is preferred over a nearly identical response.
    cost = (
        gross.float() * 5 + miss.float() + d.clamp_max(10) / 15 + a.clamp_max(25) / 55
    )
    cost[:, :, 1:] += 0.8
    target = cost.argmin(-1)
    recoverable = gross[:, :, 0] & ~gross.all(-1)
    return target, recoverable


def measure(d, a, free, selection):
    choice = selection.unsqueeze(-1)
    after = d.gather(-1, choice).squeeze(-1)
    angle = a.gather(-1, choice).squeeze(-1)
    gross = after > 10
    new = gross & (d[:, :, 0] <= 10)
    miss = error(after, angle)
    return tuple(
        int(mask.sum())
        for mask in [
            free & gross,
            free & miss,
            free & new,
            ~free & gross,
            ~free & new,
            free & (selection > 0),
        ]
    )


@torch.no_grad()
def score(net, bundle):
    x, d, a, free = bundle
    if net is None:
        return measure(d, a, free, torch.zeros_like(free, dtype=torch.long))
    return measure(d, a, free, net(x).argmax(-1))


def passed(result):
    gross, miss, new = result[:3]
    return gross <= 14 and miss <= 84 and new <= 2


def run():
    prepare()
    torch.manual_seed(43091)
    path = MODELS / "u109.pt"
    if path.exists():
        raise FileExistsError(path)
    train = load("u108train")
    dev = load("u108")
    print("gross, misses, new, aligned gross, aligned new, proposals", flush=True)
    print("initial train", score(None, train), "dev", score(None, dev), flush=True)
    assert score(None, dev)[:2] == (20, 84)
    x, d, a, _ = train
    target, hard = supervision(d, a)
    important = torch.where(hard.any(-1))[0]
    print("recoverable", int(hard.sum()), "scenes", len(important), flush=True)
    assert len(important) > 0
    net = Comparison()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    best = None
    for step in range(1, 701):
        indices = torch.cat(
            [
                torch.randint(len(target), (64,)),
                important[torch.randint(len(important), (16,))],
            ]
        )
        logits = net(x[indices])
        labels = target[indices]
        # Teach matching jointly with the choice to keep the current focus.
        main = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        peak = F.cross_entropy(
            logits[:, :, 1:].flatten(0, 1),
            d[indices, :, 1:].argmin(-1).flatten(),
            reduction="none",
        )
        valid = d[indices, :, 1:].amin(-1).flatten() < 6
        loss = main + 0.45 * peak[valid].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        optimizer.step()
        if step % 25 == 0:
            metrics = score(net, dev)
            print(step, metrics, flush=True)
            rank = (
                not passed(metrics),
                metrics[0] + max(metrics[2] - 2, 0),
                metrics[1],
                metrics[2],
                metrics[4],
            )
            if best is None or rank < best[0]:
                best = (rank, step, metrics)
                torch.save(net.state_dict(), path)
            if passed(metrics) or step - best[1] >= 200:
                break
    print("best", best[1:], "passed", passed(best[2]), checksum(path), flush=True)


if __name__ == "__main__":
    run()
