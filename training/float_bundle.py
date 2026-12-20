"""Pack the independently evaluated visual and motor modules for the closed loop."""

import sys

import torch

from brain_act.floating import FreeController
from training.float_data import BASE, OUT


def bundle(path):
    state = torch.load(BASE, weights_only=True, mmap=True)
    with torch.device("meta"):
        m = FreeController()
    unused = {"brain.board.boxes", "brain.occupation.weight"}
    for key in unused:
        del state[key]
    for prefix, name in [
        ("brain.board", "board"),
        ("brain.site", "site"),
        ("act.decoder", "decoder"),
        ("act.contact.shift", "shift"),
    ]:
        local = torch.load(OUT / (name + ".pt"), weights_only=True, mmap=True)
        for k, v in local.items():
            state[prefix + "." + k] = v
    m.load_state_dict(state, assign=True)
    torch.save(state, path)


if __name__ == "__main__":
    bundle(OUT / (sys.argv[1] + ".pt"))
