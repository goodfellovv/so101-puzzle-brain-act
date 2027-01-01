"""U227–228. Train the image comparison through the trained recurrent write gate."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.closed import Opportunity, PairedRest
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_return import base, pairs, split, validate
from training.visual_window import log_miss

PATH = MODELS / "u227.pt"


def scores(model, dataset, ids):
    ref, current, labels = dataset
    index = torch.stack([2 * ids, 2 * ids + 1], 1).flatten()
    logits = model(current[index].float() / 255, ref[index].float() / 255)
    return logits.softmax(1)[:, 0].view(-1, 2), F.cross_entropy(logits, labels[index])


def samples(k, gen=None):
    begin = torch.randint(18, 33, (k, 1), generator=gen)
    start = torch.randint(3, 10, (k, 1), generator=gen)
    distract = torch.randint(11, 14, (k, 1), generator=gen)
    length = torch.randint(1, 5, (k, 1), generator=gen)
    motion = torch.randint(k, (k, 6), generator=gen)
    return begin, start, distract, length, motion


def pattern(values, timing, returned):
    begin, start, distract, length, motion = timing
    t = torch.arange(48)[None]
    home = values[:, :1]
    near = values[:, 1:]
    variation = values[motion, 1].repeat_interleave(3, dim=1)
    # A true return stays in view, a near match can occur during repeated motion.
    suffix = variation[:, t[0] % 18]
    idle = torch.where(t < start, torch.ones_like(home), torch.zeros_like(home))
    idle = torch.where((t >= distract) & (t < distract + length), near, idle)
    valid = (t >= begin) & returned
    idle = torch.where((t >= begin) & ~valid, suffix, idle)
    idle = torch.where(valid, home, idle)
    return torch.stack([idle, torch.ones_like(idle)], -1), valid


@torch.no_grad()
def check(model, gate, ds, sequence):
    indices = torch.arange(len(ds[-1]) // 2)
    values = torch.cat([scores(model, ds, i)[0] for i in indices.split(32)])
    live, good = pattern(values, sequence, True)
    distract, _ = pattern(values, sequence, False)
    writes = log_miss(gate, torch.cat([live, distract])).exp() < 0.5
    current, false = writes.chunk(2)
    early = (current & ~good).any(1)
    valid = (current & good).any(1) & ~early
    return int(valid.sum()), int(early.sum()), int(false.any(1).sum())


def enough(old, test, prior):
    k, n = prior
    return (
        old[0] >= 253
        and test[0] >= 190
        and test[0] > n[0]
        and 2 * (192 - test[0]) <= 192 - n[0]
        and max(old[1:], default=0) <= 2
        and max(test[1:], default=0) <= 2
        and old[1] <= k[1]
        and test[1] <= n[1]
    )


def train():
    assert not PATH.exists()
    torch.manual_seed(311881)
    model = base(PairedRest(), "idle")
    gate = base(Opportunity(), "opportunity").requires_grad_(False)
    fit, novel = pairs()
    a, old = split(fit, 1536)
    b, fresh = split(novel, 1536)
    gen = torch.Generator().manual_seed(862014)
    history = [samples(n, gen) for n in (256, 192)]

    def test():
        return [
            check(model, gate, d, seq)
            for d, seq in zip((old, fresh), history, strict=True)
        ]

    prior = test()
    print("baseline", prior, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00065)
    for k in range(1, 361):
        u, aux = scores(model, a, torch.randint(768, (16,)))
        v, aux2 = scores(model, b, torch.randint(768, (48,)))
        x = torch.cat([u, v])
        evidence, good = pattern(
            x, samples(len(x)), torch.arange(len(x))[:, None] % 3 != 0
        )
        logp = log_miss(gate, evidence)
        premature = -(logp * ~good).sum(1)
        prob = -torch.expm1((logp * good).sum(1))
        loss = (
            premature.mean()
            - torch.log(prob[good.any(1)] + 1.0e-9).mean()
            + 0.22 * (aux + aux2)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        if k % 15 == 0:
            previous, new = test()
            print(k, previous, new, flush=True)
            if enough(previous, new, prior):
                torch.save(model.state_dict(), PATH)
                print("selected", k, checksum(PATH), "passed True", flush=True)
                return
    print("passed False", flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    if p.parse_args().test:
        validate(PATH, DATA / "u228.npz")
    else:
        train()
