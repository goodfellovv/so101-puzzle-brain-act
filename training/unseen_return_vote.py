"""U310. Align two neural predictions of the arm's return using training pairs."""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.closed import Opportunity, PairedRest
from brain_act.corrective_policy import ReturnView
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_moved_audit import TEMP, data
from training.unseen_return import base, pairs, split
from training.unseen_return_replay import SHA, first_request, valid
from training.unseen_texture import read
from training.unseen_visual_return import PATH

WEIGHT = MODELS / "u310.pt"


class ReturnVote(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = PairedRest()
        self.view = ReturnView()
        self.combine = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 2))

    def features(self, current, ref):
        a, b = self.local(current, ref), self.view(current, ref)
        gaps = torch.stack([x[:, 0] - x[:, 1] for x in (a, b)], 1)
        return torch.cat([gaps / 8, (gaps / 4).tanh(), gaps.tanh()], 1)

    def forward(self, current, ref):
        return self.combine(self.features(current, ref))


def model():
    m = ReturnVote()
    m.local = base(m.local, "idle")
    assert checksum(PATH) == SHA
    m.view.load_state_dict(read(PATH))
    return m.eval()


@torch.no_grad()
def extract(net, batch):
    ref, current, labels = batch
    x = torch.cat(
        [
            net.features(u.float() / 255, v.float() / 255)
            for u, v in zip(current.split(32), ref.split(32), strict=True)
        ]
    )
    return x, labels


@torch.no_grad()
def measure(head, batch):
    x, y = batch
    p = head(x).argmax(1)
    return int((p[y == 0] == 0).sum()), int((p[y == 1] == 0).sum())


def train():
    assert not WEIGHT.exists()
    torch.manual_seed(560131)
    m = model()
    groups = [split(extract(m, d), 1536) for d in pairs()]
    train = [x[0] for x in groups]
    dev = [x[1] for x in groups]
    opt = torch.optim.AdamW(m.combine.parameters(), lr=0.018)
    best, last = 10000, 0
    for step in range(1, 301):
        costs = []
        for i, (x, y) in enumerate(train):
            idx = torch.randint(len(y), (128,))
            pred = m.combine(x[idx])
            truth = y[idx]
            ce = F.cross_entropy(
                pred, truth, weight=torch.tensor([1.0, 2.8]) if i else None
            )
            old = torch.sigmoid(x[idx, 0] * 8)
            retain = F.binary_cross_entropy_with_logits(pred[:, 0] - pred[:, 1], old)
            costs.append(ce if i else ce + 0.45 * retain)
        opt.zero_grad()
        sum(costs).backward()
        opt.step()
        if step % 20:
            continue
        a, b = [measure(m.combine, ds) for ds in dev]
        risk = (256 - a[0]) + 2 * (192 - b[0]) + 4 * (a[1] + b[1])
        print(step, a, b, "errors", risk, flush=True)
        if risk < best:
            best, last = risk, step
        if a[0] >= 255 and b[0] >= 190 and a[1] <= 1 and b[1] <= 2:
            torch.save(m.combine.state_dict(), WEIGHT)
            print("trained", True, checksum(WEIGHT), flush=True)
            return
        if step - last >= 100:
            break
    print("trained", False, flush=True)


def fitted():
    m = model()
    m.combine.load_state_dict(read(WEIGHT))
    return m


@torch.inference_mode()
def interval():
    m = fitted()
    gate = base(Opportunity(), "opportunity")
    ok = 0
    for i in range(12):
        row, q, _, _, final = data(i)
        with np.load(TEMP / f"interval{i:02}.npz") as f:
            states = np.concatenate([q, f["extra"]])
            patches = torch.from_numpy(f["patches"]).permute(0, 3, 1, 2).float() / 255
        assert len(patches) == len(states) == len(q) + 30
        np.testing.assert_array_equal(states[-1], final)
        prior, new = [first_request(net, gate, patches) for net in (m.local, m)]
        good = valid(states, new, states[0])
        ok += int(prior == row["ticks"] - 1 and good is True and abs(new - prior) <= 18)
        print(i, prior, new, good, flush=True)
    print("verified", ok, "passed", ok == 12, flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--interval", action="store_true")
    if p.parse_args().interval:
        interval()
    else:
        train()
