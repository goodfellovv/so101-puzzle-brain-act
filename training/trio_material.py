"""Learn an appearance-independent grasp pose on original and procedural textures."""

from argparse import ArgumentParser

import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from training.kit_data import OUT, dataset, prepare
from training.kit_foreign_hand import DATA
from training.kit_local import examples
from training.kit_precision import own_loss
from training.neural_priority import SITES
from training.trio_projection import encode, rows
from training.trio_reference import prints
from training.trio_transfer import pose, read


@torch.no_grad()
def proposals(m, frames, t):
    z = torch.cat([m((x.float() / 255 - 0.55) * 3) for x in frames.split(8)])
    z = z.flatten(2).transpose(1, 2)
    xy = SITES + z[:, :, 1:3] * 0.008
    dist = torch.cdist(t[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist")
    chosen = (z[:, None, :, 0] - 1000 * (dist > 0.008)).argmax(-1)
    h = z.gather(1, chosen[:, :, None].expand(-1, -1, 5))
    d = dist.gather(2, chosen[:, :, None]).squeeze(-1) * 1000
    a = (
        (torch.atan2(h[:, :, 4], h[:, :, 3]) - 4 * t[:, :, 3]).cos().clamp(-1, 1).acos()
        * 45
        / torch.pi
    )
    novel = t[:, :, 4] < 0
    bad = ((a >= 10) | (d >= 3)) & novel
    return (
        int(bad.sum()),
        int((novel & (d >= 3)).sum()),
        int((novel & (a >= 10)).sum()),
        int(novel.sum()),
    )


def quality(view, old, novel):
    x, y = old
    stats = pose(view, x[:, 1], y)
    report = proposals(view.propose, *novel)
    print("original", stats[:2], "novel miss, d, yaw, n", report, flush=True)
    miss = sum(max(0, v[0] - 15) for v in stats)
    miss += max(0, sum(v[1] for v in stats) - 3) * 3
    miss += max(0, report[0] - int(0.03 * report[3]))
    return miss, sum(v[0] for v in stats) + report[0]


def fit():
    torch.manual_seed(381592)
    view = load(OUT / "k34.pt").act.attention
    x, y, a, b = torch.load(DATA, weights_only=True, mmap=True)
    images, t = dataset("train")
    original, novel = dataset("dev"), (a, b)
    opt = torch.optim.AdamW(view.propose.parameters(), lr=0.00022)
    best = (10000, 10000)
    last = 0
    for it in range(1051):
        if it % 150 == 0:
            print("step", it, end=" ", flush=True)
            now = quality(view, original, novel)
            if now < best:
                best, last = now, it
                torch.save(view.propose.state_dict(), OUT / "k46.pt")
            if best[0] == 0 or it - last >= 300 or it == 1050:
                break
        frame, label = (images[:, 1], t) if it % 3 == 2 else (x, y)
        inp, r, target = examples(frame, label)
        pred = view.propose(inp).flatten(1)
        err = (pred[:, 1:] - target).square().mul(torch.tensor([4, 4, 1, 1])).sum(-1)
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], (-r.square() / 9).exp())
        loss += (err * (r < 4.2)).mean()
        if it % 4 == 0:
            ids = torch.randint(len(t), (6,))
            loss += 0.55 * own_loss(view, images[ids, 1], t[ids])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(view.propose.parameters(), 1.5)
        opt.step()
        if it in (449, 749):
            opt.param_groups[0]["lr"] *= 0.5
    print(
        "best", last, best, "gate", best[0] == 0, checksum(OUT / "k46.pt"), flush=True
    )


@torch.no_grad()
def measure(digest):
    if digest != checksum(OUT / "k46.pt"):
        raise ValueError("Grasp encoder changed")
    m = load(OUT / "k34.pt").act.attention
    m.propose.load_state_dict(read("k46"))
    extra = encode(F.linear(rows(prints(2)), read("k45")[1]))
    m.appearance.keys = torch.nn.Parameter(torch.cat([m.appearance.keys, extra]))
    x, y = dataset("trio-dev")
    result = pose(m, x[:, 1], y)
    print(
        "wrist transfer",
        result,
        "gate",
        result[2][0] <= 19 and result[2][1] <= 6,
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = ArgumentParser()
    p.add_argument("--evaluate", metavar="SHA256")
    args = p.parse_args()
    if args.evaluate:
        measure(args.evaluate)
    else:
        fit()
