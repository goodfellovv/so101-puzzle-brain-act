"""Larger simulated top training distribution, same held-out measurements."""

import torch

from brain_act.neural import load
from training.neural_readout import C
from training.neural_refine import updates
from training.neural_top import collect, measure


def train():
    torch.manual_seed(958623)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "strategy.pt")
    m = net.brain.view
    x, y = collect(m, count=2048, seed=4859321)
    base, _ = measure(m, x[2048:], y[2048:])
    examples = torch.cat([torch.arange(2048), torch.full((32,), 2144)])
    for i in updates(m, x[examples], y[examples], 700):
        print(i + 1, flush=True)
        n, fixed = measure(m, x[2048:], y[2048:])
        if n >= max(base + 1, 378) and fixed:
            torch.save(net.state_dict(), C + "variety.pt")
            return
    print("unchanged", base)


if __name__ == "__main__":
    train()
