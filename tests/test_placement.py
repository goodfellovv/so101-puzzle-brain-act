"""K67 compatibility and separation of visual judgement from actuation."""

import inspect

import numpy as np
import pytest
import torch

from brain_act.kit import load
from brain_act.neural import text_input
from brain_act.placement import PatchVerifier
from evaluate import checksum
from training.feedback_trial import HASH, WEIGHT, fixed_plan
from training.kit_data import prepare
from training.placement_fit import BASE, objective
from trio_scene import ALL


def test_tolerance_gate_rejects_an_overpermissive_classifier():
    prior = [0.95, 0.73, 0.23, 0.27, 0, 0.96, 0.12, 0.05, 0]
    now = [0.99, 0.89, 0.18, 0.19, 0, 0.99, 0.11, 0.03, 0]
    assert objective(now, prior)[0] == 0
    for i, bad in [(1, 0.87), (2, 0.21), (5, 0.93), (6, 0.16), (8, 0.02)]:
        row = now.copy()
        row[i] = bad
        assert objective(row, prior)[0] > 0


def test_visual_inputs_and_flat_images():
    verify = PatchVerifier(
        torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(9, 1)
        )
    )
    x = torch.zeros(4, 9, 24, 24)
    assert list(inspect.signature(verify.forward).parameters) == ["x"]
    assert torch.isfinite(verify(x)).all()
    x[1, 0, 6:10] = 1
    x[2, 3, 6:10] = 1
    x[3] = x[1] + x[2]
    h = verify.features(x)
    assert h.shape == (4, 4, 151)
    assert not torch.equal(h[1, :, :-1], h[3, :, :-1])
    assert not torch.equal(h[2, :, :-1], h[3, :, :-1])


def test_unchanged_disturbance():
    plan = fixed_plan()
    assert (plan["at"], plan["part"]) == (654, 2)
    d = np.subtract(plan["before"][:2], plan["after"][:2])
    assert np.linalg.norm(d) * 1000 == pytest.approx(97.6035741)


@torch.inference_mode()
def test_registered_loader_only_changes_the_cell_verifier():
    if not BASE.exists() or not WEIGHT.exists():
        pytest.skip("install K62 and K67 weights for comparison")
    prepare()
    assert checksum(WEIGHT) == HASH
    before, after = load(BASE), load(WEIGHT)
    assert isinstance(after.brain.board.verify, PatchVerifier)
    old = before.state_dict()
    new = after.state_dict()
    for k in old.keys() | new.keys():
        if not k.startswith("brain.board.verify."):
            torch.testing.assert_close(old[k], new[k], rtol=0, atol=0)
    with torch.random.fork_rng():
        torch.manual_seed(501)
        a, b = torch.randint(0, 256, (2, 240, 320, 3), dtype=torch.uint8)
        q = torch.zeros(1, 6)
        cmd = text_input(ALL[17])
        event, g, u, _ = after(cmd, a, b, q, after.initial())
        assert event.shape == (1,) and g.shape == (1, 27) and u.shape == (1, 6)
        assert torch.isfinite(u).all()
