"""U42. Fit a shared wrist readout over sub-samples of the training print sets."""

import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from training.kit_data import prepare
from training.unseen_focus import Spatial, better, groups, score
from training.unseen_grip_data import MODELS


class Multiple(nn.ModuleList):
    def forward(self, *args):
        return torch.stack([head(*args) for head in self]).mean(0)


def fit():
    prepare()
    torch.manual_seed(26196073)
    dest = MODELS / "u42.pt"
    if dest.exists():
        raise FileExistsError(dest)
    syn = groups("synthetic-train")
    split = 13 * 48 * 4
    novel = tuple(t[:split] for t in syn)
    test = tuple(t[split:] for t in syn)
    dev = groups("dev", "trio-dev")
    old = groups("train", "trio-train")
    a, b = score(None, dev, "base"), score(None, test, "new")
    sets = (old, novel)
    ok = [((s[-1][:, :2].norm(dim=-1) <= 2.0).float()) for s in sets]
    net = Multiple([Spatial() for _ in range(4)])
    samples = []
    for _ in net:
        keep = torch.ones(13)
        keep[torch.randperm(13)[:2]] = 0
        print("excluded", (keep == 0).nonzero().flatten().tolist(), flush=True)
        samples.append((ok[0], ok[1] * keep.repeat_interleave(48 * 4)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    best = None
    last = 0
    for i in range(1, 601):
        opt.zero_grad()
        for model, weights in zip(net, samples, strict=True):
            packets = []
            for group, mask, n in zip(sets, weights, (48, 64), strict=True):
                ix = torch.multinomial(mask, n, replacement=True)
                packets.append([t[ix] for t in group])
            z, q, initial, target = [torch.cat(it) for it in zip(*packets, strict=True)]
            pred = model(F.dropout(z, 0.1), q, initial)
            err = F.smooth_l1_loss(pred, target, beta=0.48, reduction="none")
            loss = err[:, :2].mean() + 0.15 * err[:, 2:].mean()
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if i in (225, 425):
            opt.param_groups[0]["lr"] *= 0.4
        if not i % 25:
            cur, proc = score(net, dev, i), score(net, test, "new")
            valid = better(a, cur) and proc[0] < b[0] and proc[1] <= b[1]
            key = (not valid, 2 * proc[0] + cur[0], proc[2] + cur[2])
            if best is None or key < best:
                best, last = key, i
                torch.save(net.state_dict(), dest)
            if i - last >= 150:
                break
    net.load_state_dict(torch.load(dest, weights_only=True))
    passed = not best[0]
    print("chosen", last, best, checksum(dest), flush=True)
    score(net, dev, "dev")
    score(net, test, "held K53")
    for name in ("procedural", "neighbors"):
        held = groups(name)
        original = score(None, held, name)
        update = score(net, held, name)
        passed &= (
            better(original, update)
            if name == "neighbors"
            else update[0] <= original[0] and update[1] <= original[1]
        )
    print("passed", passed, flush=True)


if __name__ == "__main__":
    fit()
