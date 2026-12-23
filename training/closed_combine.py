"""Combine independently learned vision and response without modifying shared weights."""

import torch

from brain_act.floating import load
from training.closed_data import OUT, prepare


def train():
    prepare()
    net = load(OUT / "response.pt")
    visual = load(OUT / "focus.pt")
    control = load(OUT / "reliable.pt").state_dict()
    for name, p in net.state_dict().items():
        if not name.startswith("brain.activity."):
            assert torch.equal(p, control[name]), name
    for name, p in visual.state_dict().items():
        if not name.startswith("act.attention.identify."):
            assert torch.equal(p, control[name]), name
    net.act = visual.act
    torch.save(net.state_dict(), OUT / "combined.pt")
    assert all(
        torch.equal(v, net.state_dict()[k])
        for k, v in load(OUT / "combined.pt").state_dict().items()
    )
    print("shared weights verified, combined.pt saved")


if __name__ == "__main__":
    train()
