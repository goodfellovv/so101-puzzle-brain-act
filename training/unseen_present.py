"""U260-U261. Train and verify occupancy before releasing wrist correction."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.corrective_policy import ObservedSquare, Presence
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_present_data import SPLIT, file
from training.unseen_texture import read

PATH = MODELS / "u260.pt"


def data(group):
    parts = [read(file(group, i)) for i in range(SPLIT[group][2])]
    return [torch.cat(block) for block in zip(*parts, strict=True)]


@torch.no_grad()
def scores(net, dev):
    rgb, prior, truth = dev
    out = torch.cat([net(x) for x in rgb.split(32)])

    def describe(logits):
        choice = logits.argmax(1)
        return [int(choice[truth == k].sum()) for k in (0, 1)]

    return describe(prior), describe(out), describe(ObservedSquare.joint(prior, out))


def train():
    assert not PATH.exists()
    torch.manual_seed(649253)
    rgb, _, labels = data("train")
    dev = data("dev")
    assert len(labels) == 384 and len(dev[-1]) == 128
    net = Presence()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    last, best = 0, 10000
    for step in range(1, 601):
        net.train()
        j = torch.randint(len(labels), (32,))
        image = rgb[j]
        gain = torch.empty(32, 1, 1, 1).uniform_(0.92, 1.08)
        noise = torch.randn_like(image) * 0.012
        y = net((image * gain + noise).clamp(0, 1))
        loss = F.cross_entropy(y, labels[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10:
            continue
        net.eval()
        old, occ, new = scores(net, dev)
        bad, good = occ
        print(step, old, occ, new, flush=True)
        if bad == 0 and good >= 60:
            torch.save(net.state_dict(), PATH)
            print("model", checksum(PATH), "passed True", flush=True)
            return
        cost = bad * 2 + 64 - good
        if cost < best:
            best, last = cost, step
        if step - last >= 180:
            break
    print("passed False", flush=True)


def validate():
    net = Presence().eval()
    net.load_state_dict(read(PATH))
    test = data("test")
    assert len(test[-1]) == 256 and int(test[-1].sum()) == 128
    old, occ, new = scores(net, test)
    print(
        "baseline occupancy joint",
        old,
        occ,
        new,
        "passed",
        new[0] == occ[0] == 0 and occ[1] >= 124 and old[1] - new[1] <= 2,
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    (validate if p.parse_args().test else train)()
