"""U264-U265. Occupancy with normalized features and dihedral augmentation."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.corrective_policy import InvariantPresence
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_present import data, scores
from training.unseen_texture import read

PATH = MODELS / "u264.pt"


def train():
    assert not PATH.exists()
    torch.manual_seed(813793)
    rgb, _, labels = data("train")
    dev = data("dev")
    assert len(labels) == 384 and len(dev[-1]) == 128
    net = InvariantPresence()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    last, best, streak = 0, -1, 0
    for step in range(1, 601):
        net.train()
        j = torch.randint(len(labels), (32,))
        image = torch.rot90(rgb[j], int(torch.randint(4, ())), (2, 3))
        if torch.randint(2, ()):
            image = image.flip(3)
        gain = torch.empty(32, 1, 1, 1).uniform_(0.85, 1.15)
        noise = torch.randn_like(image) * 0.01
        y = net((image * gain + noise).clamp(0, 1))
        loss = F.cross_entropy(y, labels[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20:
            continue
        net.eval()
        old, occ, new = scores(net, dev)
        bad, good = occ
        streak = streak + 1 if occ == [0, 64] else 0
        print(step, old, occ, new, streak, flush=True)
        if streak >= 3:
            torch.save(net.state_dict(), PATH)
            print("model", checksum(PATH), "passed True", flush=True)
            return
        score = good + 64 - bad
        if score > best:
            best, last = score, step
        if step - last >= 180:
            break
    print("passed False", flush=True)


def validate():
    net = InvariantPresence().eval()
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
        new[0] == occ[0] == 0 and occ[1] >= 126 and old[1] - new[1] <= 2,
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    (validate if p.parse_args().test else train)()
