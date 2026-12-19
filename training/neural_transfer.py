"""Fit all 64 ACT queries, including four intermediate destinations."""

import numpy as np
import torch

from brain_act.neural import ActionDecoder, Controller, RecurrentQuery
from expert.expert import AssemblyExpert
from task import Goal
from training.neural_actions import train
from training.neural_core import history, transitions
from training.neural_destinations import drop_targets
from training.neural_options import labels as grasp
from training.neural_park import labels
from training.neural_readout import C
from training.neural_strategy import augmented


def samples(s):
    yield from augmented(s)
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    stage = grasp(e, 2, 0.19, 0.0)[-1]
    turns = np.linspace(-2.9, 2, 64)
    x = np.zeros((len(turns), 6))
    x[:, 0] = turns
    for j, dst in enumerate(drop_targets()):
        y = []
        for roll in turns:
            start = stage.copy()
            start[4] = roll
            y.append(labels(start, dst, e.home))
        yield 60 + j, x.copy(), np.stack(y)


def run():
    torch.manual_seed(456950)
    recurrent = RecurrentQuery()
    history(recurrent)
    transitions(recurrent)
    torch.save(recurrent.state_dict(), C + "extended.pt")
    torch.manual_seed(34983)
    decoder = ActionDecoder()
    train(decoder, samples, "transfer.pt")


def package():
    m = Controller().eval()
    base = torch.load(C + "forecast.pt", weights_only=True)
    state = {
        k: v
        for k, v in base.items()
        if not k.startswith(("brain.", "act.core.", "act.decoder."))
    }
    state.update(
        {
            "brain." + k: v
            for k, v in torch.load(C + "space.pt", weights_only=True).items()
        }
    )
    for key, name in [("core", "extended"), ("decoder", "transfer")]:
        state.update(
            {
                "act." + key + "." + k: v
                for k, v in torch.load(C + name + ".pt", weights_only=True).items()
            }
        )
    m.load_state_dict(state)
    torch.save(state, C + "relocate.pt")


if __name__ == "__main__":
    import sys

    if "package" in sys.argv:
        package()
    else:
        run()
