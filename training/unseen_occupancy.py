"""Measure and train scene-level evidence of kit membership on disjoint prints."""

from argparse import ArgumentParser

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from brain_act.fragment import FragmentReadout
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_consider import cache, measure
from training.unseen_contrast import groups
from training.unseen_fragment import baseline_weights, draw
from training.unseen_grip_data import DATA, MODELS
from training.unseen_set_check import FROZEN
from training.unseen_similar import DEV, TRAIN, inputs
from training.unseen_similar import measure as score
from training.unseen_texture import read


def frozen():
    prepare()
    assert checksum(MODELS / "u132.pt") == FROZEN
    head = ContrastHead()
    head.load_state_dict(baseline_weights())
    model = FragmentReadout()
    model.load_state_dict(read(MODELS / "u132.pt"))
    return head.eval().requires_grad_(False), model.eval().requires_grad_(False)


@torch.inference_mode()
def diagnose():
    head, model = frozen()
    x, old, target = inputs(TRAIN)
    scores = torch.cat(
        [model(f, b) for f, b in zip(x.split(32), old.split(32), strict=True)]
    )
    prior = scores[:, 2]
    count = head.count(prior.sigmoid().sort(-1).values).argmax(-1)
    n = target.sum(1)
    missing = (n == 4) & ((prior <= 0).any(1) | (count != 4))
    other = n == 3
    assert int(other.sum()) == 320 and (n == 4).sum() == 320
    # Compare like-for-like: only the 4 neural slots and the 4 identities in kit 2.
    weakest = x[:, :4, 8:, [2, 8]].amax(2).amin(1)
    above = weakest[missing, None] - weakest[other][None]
    auc = ((above > 0).float() + 0.5 * (above == 0)).mean((0, 1))
    print(
        "full errors",
        int(missing.sum()),
        "three",
        int(other.sum()),
        "auc colour, contrast",
        auc.tolist(),
    )
    print("passed", bool(missing.sum() >= 12 and auc.max() >= 0.70))


def datasets(head, held):
    control = [cache(head, d) for d in groups(held, "u20")]

    def batch(f):
        src = read(DATA / f)
        return cache(head, src), src[2]

    if held:
        return control, [batch(f"u72-{j}.pt") for j in range(4)]
    extra = [batch(f"u74-{j}.pt")[0] for j in range(8)]
    return [*control, tuple(torch.cat(t) for t in zip(*extra, strict=True))]


def rank_complete(logits, truth):
    # A missing target makes the whole arrangement incomplete. Only the training
    # loss uses the count labels or constructs pairs across scenes.
    score = -torch.logsumexp(-2 * logits.flatten(0, 1), -1) / 2
    full = truth == 4
    near = truth == 3
    risk = F.binary_cross_entropy_with_logits(
        score, full.float(), weight=1 + 4 * (~full).float()
    )
    pair = F.softplus(1.5 + score[near, None] - score[full][None])
    return risk + 0.4 * pair.sum() / max(1, pair.numel())


def loss_on(head, model, data, novel, rank):
    x, old, y = data
    logits, number, change = model.estimate(x, old)
    if novel:
        logits, number, change, y = (
            logits[:, 2:],
            number[:, 2:],
            change[:, 2:],
            y[:, None],
        )
    truth = y.sum(-1).long().flatten()
    answer = head.count(logits.sigmoid().sort(-1).values)
    a = F.cross_entropy(number.flatten(0, 1), truth)
    b = F.cross_entropy(answer.flatten(0, 1), truth)
    c = F.binary_cross_entropy_with_logits(
        logits, y.float(), pos_weight=torch.tensor(1.45)
    )
    loss = c + 0.4 * b + 0.18 * a + 0.0007 * change.square().mean()
    return loss + 0.21 * rank_complete(logits, truth) if rank else loss


def train(rank=False):
    from brain_act.occupancy import Occupancy

    head, resolver = frozen()
    torch.manual_seed(2357731)
    dest = MODELS / ("u170.pt" if rank else "u166.pt")
    if dest.exists():
        raise FileExistsError(dest)
    train, dev = inputs(TRAIN), inputs(DEV)
    controls = datasets(head, True)
    familiar = datasets(head, False)
    model = Occupancy(resolver)
    opt = torch.optim.AdamW(model.module.parameters(), lr=0.005)
    best, last = None, 0
    for i in range(526):
        if not i % 25:
            with torch.no_grad():
                result = score(head, model, dev)
                val = measure(head, model, *controls)
                print(i, "novel", result, "control", val, flush=True)
                a, b, _, d, e = val
                n, errors, false, missing = result
                if i == 0:
                    assert (n, errors[4], false, missing) == (44, 14, 1, 38)
                gaps = [
                    n - 40,
                    errors[4] - 11,
                    false - 1,
                    missing - 38,
                    1773 - a,
                    214 - b,
                    d - 32,
                    e - 84,
                ]
                key = (sum(max(0, g) for g in gaps), n, errors[4], false, missing)
                if best is None or key < best:
                    torch.save(model.module.state_dict(), dest)
                    last, best = i, key
                if not best[0] or i - last >= 175 or i == 525:
                    break
        samples = [
            draw(d, size) for d, size in zip(familiar, (8, 10, 10, 24), strict=True)
        ]
        batch = [torch.cat(t) for t in zip(*samples, strict=True)]
        loss = 0.65 * loss_on(head, model, batch, False, rank)
        loss = loss + loss_on(head, model, draw(train, 80), True, rank)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.module.parameters(), 2)
        opt.step()
    print("chosen", last, checksum(dest), "passed", best[0] == 0, flush=True)


@torch.inference_mode()
def transfer(rank=False):
    from brain_act.occupancy import Occupancy

    head, base = frozen()
    variant = Occupancy(base)
    variant.module.load_state_dict(read(MODELS / ("u170.pt" if rank else "u166.pt")))
    ok = True
    total, changed = 0, 0
    for name, n in [("u91", 12), ("u136", 8)]:
        data = inputs((name, 0, 0, n))
        a, b = [score(head, m, data) for m in (base, variant)]
        assert a[0] == (57 if n == 12 else 77)
        print(name, a, b, flush=True)
        total += a[0]
        changed += b[0]
        ok &= (
            b[0] <= a[0] + 2
            and b[1][4] <= a[1][4]
            and b[1][0] <= a[1][0]
            and b[2] <= a[2]
        )
    print("passed", ok and changed <= 0.95 * total, flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("task", choices=["diagnose", "train", "transfer"])
    p.add_argument("--rank", action="store_true")
    args = p.parse_args()
    if args.task == "diagnose":
        diagnose()
    elif args.task == "train":
        train(args.rank)
    else:
        transfer(args.rank)
