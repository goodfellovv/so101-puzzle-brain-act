"""Sensor boundary, free text, hand feedback and stopping tests for the VLA branch."""

import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from brain_act.router import Observation
from task import COMMANDS, GOALS


@pytest.fixture(scope="module")
def actor():
    path = Path("checkpoints/VLA2.pt")
    if not path.exists():
        pytest.skip("Fetch VLA2.pt")
    from brain_act.vla import load

    return load(path)


def test_vla_sensor_boundary():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import brain_act.vla
for k in ('mujoco','sim','expert','training','task','evaluate','brain_act.policy','brain_act.hierarchy','brain_act.chunks'):
    assert k not in sys.modules,k
""",
        ],
        check=True,
    )


@torch.inference_mode()
def test_instruction(actor):
    for f, cmd in enumerate(COMMANDS.values()):
        assert actor.language(cmd).tolist() == [f, 0, 0]
    for s, target in [
        ("Давай пока только верхний ряд для банана", [3, 1, 0]),
        ("Для груши начни с нижнего левого угла", [4, 0, 3]),
        ("Остановись сейчас", [6, 0, 0]),
    ]:
        assert actor.language(s).tolist() == target


@torch.inference_mode()
def test_goal_verification(actor):
    for f, name in enumerate(COMMANDS):
        intent = torch.tensor([f, 0, 0])
        ids = torch.tensor([m * 24 + face * 4 for m, face, _ in GOALS[name]])
        for flags in itertools.product(range(2), repeat=4):
            request = actor.reason.at_table(intent, torch.tensor(flags), ids)
            expected = flags.index(0) if 0 in flags else 4
            assert request == expected
        full = torch.ones(4, dtype=torch.long)
        for invalid in [ids + 1, ids.roll(1), ids // 24 * 24 + (ids + 4) % 24]:
            assert actor.reason.at_table(intent, full, invalid) == 5
        intent[2] = 4
        assert actor.reason.at_table(intent, full * 0, ids) == 3
        intent[1] = 1
        assert actor.reason.at_table(intent, torch.tensor([1, 1, 0, 0]), ids) == 4


@torch.inference_mode()
def test_live_orientation_changes_action(actor):
    actions = {
        actor.reason.holding(torch.tensor(2), torch.tensor(k), 0, 1, torch.zeros(4))
        for k in range(24)
    }
    assert len(actions) > 3
    assert not any(
        isinstance(m, (torch.nn.GRUCell, torch.nn.GRU)) for m in actor.modules()
    )


@torch.inference_mode()
def test_reset_after_dropped_window(actor):
    actor.reset()
    rgb = np.zeros((480, 640, 3), dtype="uint8")
    q = np.array([0.0, -0.25, 0.27, 1.55, 0.0, -0.10])
    obs = Observation("Собери грушу.", rgb, rgb, q)
    u = actor(obs)
    assert actor.decision == ("recover",) and 1 <= len(u) <= 48
    again = actor(obs)
    assert actor.decision == ("repeat",)
    np.testing.assert_array_equal(again, u)
    actor.reset()
    assert not actor.pending and actor.sent is None and actor.intent is None


@torch.inference_mode()
def test_neighbor_context_changes_selected_skill(actor):
    empty = torch.zeros(4)
    left_for_last = torch.tensor([1, 1, 0, 1])
    choices = [
        actor.reason.holding(torch.tensor(5), torch.tensor(20), 2, 2, x)
        for x in (empty, left_for_last)
    ]
    assert choices[0] == 4
    assert choices[1] < 3
