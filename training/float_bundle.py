"""Pack the independently evaluated visual and motor modules for the closed loop."""

import sys

import torch

from brain_act.floating import FreeController
from training.float_data import BASE, OUT


def bundle(path, quality=False, edges=False, shrink=False, varied=False, gap=False):
    if gap:
        net = torch.load(OUT / "f37.pt", weights_only=True, mmap=True)
        for k, t in torch.load(OUT / "gap.pt", weights_only=True, mmap=True).items():
            net["act.decoder." + k] = t
        torch.save(net, path)
        return
    state = torch.load(BASE, weights_only=True, mmap=True)
    with torch.device("meta"):
        m = FreeController()
    unused = {"brain.board.boxes", "brain.occupation.weight"}
    for key in unused:
        del state[key]
    for prefix, name in [
        ("brain.board", "board"),
        ("brain.site", "quality" if quality else "site"),
        ("act.decoder", "shrink" if shrink else "edges" if edges else "decoder"),
        ("act.contact.shift", "varied" if varied else "shift"),
    ]:
        local = torch.load(OUT / (name + ".pt"), weights_only=True, mmap=True)
        for k, v in local.items():
            state[prefix + "." + k] = v
    m.load_state_dict(state, assign=True)
    torch.save(state, path)


if __name__ == "__main__":
    bundle(
        OUT / (sys.argv[1] + ".pt"),
        "--quality" in sys.argv,
        "--edges" in sys.argv,
        "--shrink" in sys.argv,
        "--varied" in sys.argv,
        "--gap" in sys.argv,
    )
