"""Contract and feedback tests for the shipped CPU model."""

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from brain_act.chunks import expand
from brain_act.policy import classify, load, onehot
from brain_act.router import Observation


def test_runtime_has_no_training_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import brain_act.policy
for key in ('mujoco','sim','expert','training','task','evaluate','torch'):
    assert key not in sys.modules, key
""",
        ],
        check=True,
    )


def test_polynomial_head_uses_cross_terms():
    values = expand([[2, 3, 5]])
    assert values.shape == (1, 20)
    assert 30 in values


@pytest.fixture(scope="module")
def actor():
    path = Path("checkpoints/T10.npz")
    if not path.exists():
        pytest.skip("Fetch the T10 checkpoint for integration tests")
    return load(path)


def test_all_slot_decisions_and_grasp_failure(actor):
    q = np.array([1.39626, -1.047, 1.047, 0.4363, 0.0, 0.0])
    for mask in itertools.product(range(2), repeat=4):
        pred = classify(actor.w, "gate", np.r_[q, mask])
        assert pred == next((i for i, v in enumerate(mask) if not v), 6)
    for roll in (-2.0, 0.0, 1.7):
        x = np.r_[0.0, -0.25, 0.27, 1.55, roll]
        for gap, label in [(-0.1, 5), (0.30, 4)]:
            assert classify(actor.w, "gate", np.r_[x, gap, np.ones(4)]) == label


def test_memory_reaches_valid_release_for_every_command(actor):
    w = actor.w
    for cmd, face, q, h in itertools.product(range(6), range(6), range(4), range(2)):
        initial = classify(
            w,
            "intent",
            np.r_[onehot(6, cmd), onehot(6, face), onehot(4, q), onehot(2, h)],
        )
        for cell in range(4):
            state = initial
            last = 3
            for _ in range(5):
                mode = classify(
                    w,
                    "motor",
                    np.r_[onehot(4, cell), onehot(24, state), onehot(4, last)],
                )
                if mode >= 3:
                    assert last != 3
                    assert f"release{cell}_{mode - 4}" in w
                    break
                state = classify(w, "memory", np.r_[onehot(24, state), onehot(3, mode)])
                last = mode
            else:
                pytest.fail("Nonterminating motion sequence")


def test_empty_grasp_and_stop_are_learned_decisions(actor):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    q = np.array([0.0, -0.25, 0.27, 1.55, 0.0, -0.1])
    actor.reset()
    obs = Observation(actor.w["commands"][0], image, image, q)
    actions = actor(obs)
    assert actor.decision == 5 and actions.shape == (52, 6)
    assert np.isfinite(actions).all()
    full = image.copy()
    full[30:460, 100:560] = 255
    assert actor(Observation(obs.command, full, image, actions[-1])) is None
    actor.reset()
    assert actor.cell is None and actor.slots is None and actor.state is None
