"""Install the independently validated local visual head in the two-network checkpoint."""

import torch

from brain_act.neural import load
from training.neural_border import datasets, measure
from training.neural_readout import C

if __name__ == "__main__":
    torch.backends.nnpack.set_flags(False)
    net = load(C + "patient.pt")
    state = {
        k: v
        for k, v in net.state_dict().items()
        if not k.startswith("brain.board.verify.")
    }
    head = torch.load(C + "local.pt", weights_only=True)
    state.update({"brain.board.verify." + k: v for k, v in head.items()})
    torch.save(state, C + "confirmed.pt")
    net = load(C + "confirmed.pt")
    _, _, cx, cy = datasets()
    assert measure(net.brain.board, cx, cy) == (33, 0, 138, 167)
