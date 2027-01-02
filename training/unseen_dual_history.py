"""U321–322. Joint readout of two trained recurrent visual histories."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.closed import Opportunity
from brain_act.history_policy import DualHistory
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_motion_clips import DEV, TRAIN
from training.unseen_mounted_clips import evaluate
from training.unseen_return import base
from training.unseen_temporal_return import dataset, interval, load_gate
from training.unseen_texture import read

OUT = MODELS / "u321.pt"


def make_history():
    return DualHistory(
        load_gate().requires_grad_(False),
        base(Opportunity(), "opportunity").requires_grad_(False),
    )


@torch.no_grad()
def traces(net, examples, extra, training=False):
    x, y = examples
    result = []
    for start in range(0, len(x), 12):
        batch = x[start : start + 12]
        n = len(batch)
        initial = F.pad(batch[:, :1], (0, 1))
        first, _ = net.features(initial, torch.zeros(n, net.width))
        if training:
            early = torch.randint(1, 16, (n, 15)).sort(1).values
            retreat = torch.randint(26, 51, (n, 25)).sort(1).values
        else:
            early = torch.arange(1, 16).expand(n, -1)
            retreat = torch.arange(26, 51).expand(n, -1)
        middle = (
            torch.arange(16, 26).repeat(2 + extra // 10)[: 10 + extra].expand(n, -1)
        )
        seq = torch.cat([early, middle, retreat, torch.full((n, 18), 50)], 1)
        source = F.pad(batch[torch.arange(n)[:, None], seq], (0, 1), value=1)
        encoded, _ = net.features(source, torch.zeros(n, net.width))
        signal = (seq >= 1 + y[start : start + n, None]).long().cumsum(1)
        result.append((first[:, 0].clone(), encoded, signal))
    return [torch.cat(a) for a in zip(*result, strict=True)]


@torch.no_grad()
def judge(net, cache):
    start, x, t = cache
    failed = int((net.score(start).argmax(1) == 0).sum())
    scores = torch.cat([net.score(s).argmax(-1) for s in x.split(12)])
    early = int(((scores == 1) & (t == 0)).any(1).sum())
    missed = int((scores.amax(1) == 0).sum())
    return failed, early, missed


def train():
    assert not OUT.exists()
    torch.manual_seed(890771)
    net = make_history()
    fit, dev = dataset(TRAIN), dataset(DEV)
    short = traces(net, dev, 0)
    long = traces(net, dev, 444)
    assert long[1].size(1) == 512
    samples = [
        traces(net, fit, t, u)
        for t, u in [(0, False), (24, True), (81, True), (174, False)]
    ]
    opt = torch.optim.AdamW(net.score.parameters(), lr=0.005)
    best, last = 100000, 0
    for step in range(1, 441):
        start, contexts, length = samples[int(torch.randint(len(samples), ()))]
        idx = torch.randint(len(start), (48,))
        features = contexts[idx]
        time = length[idx]
        target = (time >= 5).long()
        cost = F.cross_entropy(
            net.score(features).transpose(1, 2), target, reduction="none"
        )
        weight = torch.where((time > 0) & (time < 8), 0.18, 1.0)
        initial = F.cross_entropy(
            net.score(start[idx]), torch.ones(len(idx), dtype=torch.long)
        )
        loss = (cost * weight).mean() + 0.12 * initial
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20:
            continue
        a, b = [judge(net, c) for c in (short, long)]
        print(step, "start error, early, missed", a, b, flush=True)
        rank = sum(s + 3 * e + m for s, e, m in [a, b])
        if rank < best:
            best, last = rank, step
        if all(s == e == 0 and m <= 1 for s, e, m in [a, b]):
            torch.save(net.score.state_dict(), OUT)
            print("trained True", checksum(OUT), flush=True)
            return
        if step - last >= 120:
            break
    print("trained False", flush=True)


def check():
    net = make_history().eval()
    net.score.load_state_dict(read(OUT))
    interval(net)
    evaluate(net)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["train", "check"])
    {"train": train, "check": check}[p.parse_args().task]()
