"""U307. Compare complete and spoiled boards with replay of the initial verifier."""

import argparse

import torch
from torch.nn import functional as F

from evaluate import checksum
from training.unseen_context_stop import (
    SquareContext,
    accepted,
    auxiliary,
    brain_only,
    encode,
    independent,
    scores,
)
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

WEIGHT = MODELS / "u307.pt"


@torch.no_grad()
def legacy(head):
    original = read(DATA / "u56.pt")[:2]
    x = torch.cat([part[0] for part in original])
    y = torch.cat(
        [torch.tensor([0, 0, 1, 2, 3])[original[0][1]], original[1][1].clamp_max(3)]
    )
    old = torch.cat([head(b) for b in x.split(48)])
    return x, old, y


def history_loss(net, batch):
    x, old, y = batch
    idx = torch.randint(len(x), (8, 4))
    logits = net(x[idx], old[idx]).mean(2).squeeze(-1)
    target = old[idx].mean(2).squeeze(-1)
    soft = F.binary_cross_entropy_with_logits(logits, target.sigmoid())
    hard = F.binary_cross_entropy_with_logits(logits, (y[idx] == 0).float())
    return soft + 0.2 * hard


def loss(net, batch, geometry, step):
    x, old, _, truth = batch
    idx = torch.randint(len(x), (32,))
    y = truth[idx]
    h = net.hidden(x[idx], old[idx])
    new = (old[idx] + net.quality(h)).mean(2).squeeze(-1)
    good = y == 0
    more = min(1.0, step / 60)
    weight = torch.tensor([1.0 + 4 * more, 2.0, 2.0, 2.0])[y]
    delta = F.smooth_l1_loss(net.regress(h), geometry[idx], reduction="none").sum(-1)
    motion = (delta * (y != 3).unsqueeze(-1)).mean()
    cls = F.cross_entropy(
        net.types(h).mean(2).flatten(0, 1),
        y.flatten(),
        weight=torch.tensor([1.0, 3.0, 3.0, 3.0]),
    )
    pred = F.binary_cross_entropy_with_logits(new, good.float(), weight=weight)
    before = old[idx].mean(2).squeeze(-1).sigmoid()
    regret = ((before - new.sigmoid()).relu().square() * good).mean()
    return pred + 0.12 * cls + 0.42 * motion + 3 * more * regret


def run():
    assert not WEIGHT.exists()
    brain = brain_only()
    torch.manual_seed(4156037)
    judge = brain.board.verify.judge
    train, dev = encode(judge, "u68", range(8)), encode(judge, "u68", range(8, 12))
    base = scores(brain, dev)
    print(
        "baseline",
        base.tolist(),
        "examples",
        dev[-1].sum(1).bincount().tolist(),
        flush=True,
    )
    geometry = auxiliary()
    replay = legacy(judge)
    net = SquareContext()
    assert torch.equal(scores(brain, dev, net), base)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = int(base.sum())
    improved = 0
    for step in range(1, 501):
        net.train()
        objective = loss(net, train, geometry, step) + 0.45 * history_loss(net, replay)
        opt.zero_grad()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step % 25:
            continue
        net.eval()
        result = scores(brain, dev, net)
        if int(result.sum()) < best:
            best, improved = int(result.sum()), step
        print(step, result.tolist(), "best", best, improved, flush=True)
        if accepted(result, base) and 100 * result.sum() <= 65 * base.sum():
            torch.save(net.state_dict(), WEIGHT)
            print("passed", True, checksum(WEIGHT), flush=True)
            return
        if step - improved >= 150:
            break
    print("passed", False, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--independent", action="store_true")
    if p.parse_args().independent:
        independent(WEIGHT)
    else:
        run()
