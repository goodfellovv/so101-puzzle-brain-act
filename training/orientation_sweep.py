"""Enumerate observed orientations against learned VLA3 decisions without simulation."""

import argparse
import itertools
from collections import Counter

import numpy as np
import torch

from brain_act.reasoning import Reasoning
from task import COMMANDS, GOALS
from training.train_brain import ALL, BASES, TRANSFORMS, Z, token


@torch.inference_mode()
def run(checkpoint):
    bundle = torch.load(checkpoint, mmap=True, weights_only=True)
    old = bundle["model"]
    net = Reasoning()
    net.load_state_dict(
        {k[len("reason.") :]: v for k, v in old.items() if k.startswith("reason.")}
    )
    net.eval()
    return measure(net, bundle.get("turn_length", 316))


@torch.inference_mode()
def measure(net, turn_length):
    counts = np.zeros((6, 4, 24), int)
    correct = 0
    for goal, fruit in enumerate(COMMANDS):
        for cell, (_, face, _) in enumerate(GOALS[fruit]):
            filled = (torch.arange(4) < cell).long()
            for v, init in enumerate(ALL):
                state = init
                last = 3
                for n in range(5):
                    a = net.holding(
                        torch.tensor(goal),
                        torch.tensor(token(state)),
                        cell,
                        last,
                        filled,
                    )
                    if a >= 3:
                        final = np.linalg.matrix_power(Z, a - 4) @ state @ BASES[face]
                        correct += int(np.array_equal(final, np.eye(3)) and n > 0)
                        counts[goal, cell, v] = n
                        break
                    last = a
                    state = TRANSFORMS[a] @ state
                else:
                    raise ValueError((goal, cell, v))
    print("ideal orientation", correct, "/576")
    print("turn counts", Counter(counts.flatten().tolist()))
    turns = np.array(list(itertools.product(*counts[0]))).sum(1)
    assert all(np.array_equal(np.sort(row), np.sort(counts[0])) for row in counts)
    ticks = 4 * (145 + 156) + turns * turn_length
    print(
        "timed out combinations per fruit",
        int((ticks > 5000).sum()),
        "of",
        len(ticks),
        "max ticks",
        int(ticks.max()),
    )

    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", default="checkpoints/VLA3R.pt")
    run(parser.parse_args().checkpoint)
