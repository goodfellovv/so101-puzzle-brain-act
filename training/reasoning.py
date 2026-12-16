"""Crossed supervision for closed-loop decisions. No demonstration tables in deployed weights."""

import numpy as np
import torch

from brain_act.policy import classify, onehot
from brain_act.reasoning import (
    Reasoning,
    board_inputs,
    categorical,
    verification_inputs,
)
from task import COMMANDS, GOALS
from training.executive import teach


def cross(*sizes):
    return torch.cartesian_prod(*(torch.arange(i) for i in sizes)).T


def main():
    torch.manual_seed(91210)
    r = Reasoning(motor_features=32)
    w = dict(np.load("checkpoints/T10.npz"))
    lang, v = cross(6, 24)
    labels = torch.tensor(
        [
            classify(
                w,
                "intent",
                np.r_[onehot(6, g), onehot(6, a // 4), onehot(4, a % 4), onehot(2, 0)],
            )
            for g, a in zip(lang.tolist(), v.tolist(), strict=True)
        ]
    )
    teach(r.relate, [lang, v], labels, 0.003, "relation")
    c, state, last = cross(4, 24, 4)
    x = categorical((c, 4), (state, 24), (last, 4))
    y = torch.tensor([classify(w, "motor", z) for z in x.numpy()])
    teach(r.motor, [x], y, 0.023, "skill")
    g, cell, identity = cross(7, 4, 96)
    expected = torch.tensor(
        [[24 * m + 4 * f for m, f, _ in GOALS[fruit]] for fruit in COMMANDS]
        + [[-1] * 4]
    )
    valid = (expected[g, cell] == identity).long()
    teach(r.verify, [verification_inputs(g, cell, identity)], valid, 0.018, "verify")
    # Include every combination of occupancy and recognition, even on empty squares.
    scope, priority, occ, ok, unknown = cross(9, 5, 16, 16, 2)
    include = torch.tensor([15, 3, 12, 5, 10, 1, 2, 4, 8])[scope]
    targets = torch.full_like(scope, 4)
    for i in reversed(range(4)):
        targets[((include & ~occ) >> i) & 1 == 1] = i
    override = ((include & ~occ) & (1 << (priority - 1).clamp(min=0))) != 0
    use = (priority != 0) & override
    targets[use] = priority[use] - 1
    targets[((include & occ & ~ok) != 0) | (unknown == 1)] = 5
    xboard = board_inputs(
        scope,
        priority,
        occ[:, None] >> torch.arange(4) & 1,
        ok[:, None] >> torch.arange(4) & 1,
        unknown,
    )
    teach(r.board, [xboard], targets, 0.008, "board")
    torch.save(r.state_dict(), "checkpoints/C02.pt")
    np.savez_compressed(
        "data/vla/reasoning.npz",
        language=lang.numpy(),
        visual=v.numpy(),
        orientation=labels.numpy(),
        control=x.numpy(),
        action=y.numpy(),
        verify=valid.numpy(),
        board=xboard.numpy(),
        target=targets.numpy(),
    )


if __name__ == "__main__":
    main()
