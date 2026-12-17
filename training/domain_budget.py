"""Duration limits under perfect observations and perfect motor execution."""

import itertools
from collections import Counter

import numpy as np
import torch

from brain_act.reasoning import Reasoning
from evaluate import ACCEPTANCE_TICKS
from task import COMMANDS, GOALS
from training.train_brain import ALL, BASES, TRANSFORMS, Z, token


@torch.inference_mode()
def run():
    base = torch.load("checkpoints/S11.pt", weights_only=True, mmap=True)
    side = torch.load("checkpoints/S12.pt", weights_only=True, mmap=True)
    reasoning = Reasoning()
    state = {k[7:]: v for k, v in base["model"].items() if k.startswith("reason.")}
    for k, v in state.items():
        assert torch.equal(side["model"]["reason." + k], v)
    reasoning.load_state_dict(state)
    reasoning.eval()
    counts = np.zeros((6, 4, 24), int)
    for goal, fruit in enumerate(COMMANDS):
        for cell, (_, face, _) in enumerate(GOALS[fruit]):
            filled = (torch.arange(4) < cell).long()
            for v, initial in enumerate(ALL):
                rotation, previous = initial, 3
                for n in range(5):
                    a = reasoning.holding(
                        torch.tensor(goal),
                        torch.tensor(token(rotation)),
                        cell,
                        previous,
                        filled,
                    )
                    if a >= 3:
                        final = (
                            np.linalg.matrix_power(Z, a - 4) @ rotation @ BASES[face]
                        )
                        if not np.array_equal(final, np.eye(3)) or n < 1:
                            raise ValueError(
                                "Wrong orientation or unsupported direct placement"
                            )
                        counts[goal, cell, v] = n
                        break
                    rotation, previous = TRANSFORMS[a] @ rotation, a
                else:
                    raise ValueError("More than four turns")
    print(
        "ideal final orientations",
        counts.size,
        "distribution",
        dict(Counter(counts.flatten().tolist())),
    )
    turns = np.array(list(itertools.product(*counts[0]))).sum(1)
    assert all(np.array_equal(np.sort(row), np.sort(counts[0])) for row in counts)
    print("combinations per fruit", len(turns))
    for transfers in range(3):
        fixed = 32 + 4 * (145 + 150) + 305 * transfers
        for model, extra in [
            ("S11", 316 * turns),
            ("S12", 4 * (291 + 28) + 270 * (turns - 4)),
        ]:
            # The actor has to be called once more to issue its explicit STOP.
            t = fixed + extra
            print(
                model,
                "temporary moves",
                transfers,
                "no time for STOP",
                int((t >= ACCEPTANCE_TICKS).sum()),
                "max",
                int(t.max()),
            )


if __name__ == "__main__":
    run()
