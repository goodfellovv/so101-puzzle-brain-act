import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from brain_act.executive import text_vector
from brain_act.router import Observation
from task import COMMANDS


@pytest.fixture(scope="module")
def hierarchy():
    checkpoint = Path("checkpoints/H15.pt")
    if not checkpoint.exists():
        pytest.skip("Download H15.pt for hierarchy tests")
    from brain_act.hierarchy import load

    return load(checkpoint)


def test_no_planner_teacher_or_sim_dependency():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import brain_act.hierarchy
for name in ['mujoco','sim','expert','training','task','evaluate','brain_act.policy','brain_act.chunks']:
    assert name not in sys.modules, name
""",
        ],
        check=True,
    )


@torch.inference_mode()
def test_all_commands_distinguished(hierarchy):
    brain = hierarchy.brain
    commands = torch.stack([text_vector(s) for s in COMMANDS.values()])
    vis, reg, txt = torch.cartesian_prod(
        torch.arange(24), torch.arange(16), torch.arange(6)
    ).T
    orientations = brain.ground(commands[txt], vis, reg).argmax(1).reshape(-1, 6)
    assert all(len(set(row)) == 6 for row in orientations.tolist())
    for order in itertools.permutations(range(4)):
        for cell in range(4):
            assert brain.select(torch.tensor(order) * 24, cell) == order.index(cell)


@torch.inference_mode()
def test_recurrent_termination(hierarchy):
    seq = hierarchy.brain.sequence
    for initial in range(96):
        hidden = seq.start(torch.tensor([initial]))
        for turns in range(5):
            token = seq.action(hidden).argmax(1)
            if int(token) >= 3:
                assert turns > 0
                break
            hidden = seq.advance(hidden, token)
        else:
            pytest.fail("nonterminating motor cycle")


@torch.inference_mode()
def test_gate_and_reset(hierarchy):
    hierarchy.reset()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    q = np.array([0.0, -0.25, 0.27, 1.55, 0.0, -0.10])
    retry = hierarchy(Observation(COMMANDS["груша"], rgb, rgb, q))
    assert hierarchy.decision == ("recover",) and retry.shape == (52, 6)
    assert np.isfinite(retry).all()
    full = rgb.copy()
    full[30:460, 100:560] = 255
    assert hierarchy(Observation(COMMANDS["груша"], full, rgb, retry[-1])) is None
    assert hierarchy.decision == ("stop",)
    hierarchy.reset()
    assert (
        hierarchy.scene is None
        and hierarchy.hidden is None
        and hierarchy.previous is None
    )


@torch.inference_mode()
def test_action_heads_depend_on_attention_and_sensing(hierarchy):
    for net, goal, x, n in [
        (hierarchy.pick, [2], [0.0] * 5, 145),
        (hierarchy.turn, [0, 0], [0.0], 316),
        (hierarchy.place, [0, 0, 0], [0.0], 156),
    ]:
        a = net.predict(goal, x)
        assert a.shape == (n, 6) and np.isfinite(a).all()
        perturbed = net.predict(goal, [0.4] + x[1:])
        assert np.max(np.abs(a - perturbed)) > 1.0e-5
        # Removing the decoded query features must remove the joint prediction.
        handle = net.decoder.register_forward_hook(lambda m, i, out: out * 0)
        try:
            assert not np.allclose(a, net.predict(goal, x))
        finally:
            handle.remove()


@torch.inference_mode()
def test_open_and_closed_misses_both_request_recovery(hierarchy):
    gate = hierarchy.brain.gate
    for flags in itertools.product(range(2), repeat=4):
        for roll in (-1.6, 0.0, 1.65):
            for gap, expected in [(-0.1, 5), (0.30, 4), (0.49, 5)]:
                x = torch.tensor([0.0, -0.28, 0.3, 1.55, roll, gap, *flags])
                assert int(gate(x).argmax()) == expected
