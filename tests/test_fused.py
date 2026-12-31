"""Contract checks for the combined ACT and the six-fruit acceptance suite."""

import inspect

import numpy as np
import pytest
import torch

from brain_act.kit import load
from brain_act.neural import text_input
from evaluate import checksum
from library_series import CROSS, FULL, TRIO_DISTRIBUTIONS, cases
from reference_policy import feature
from training.kit_data import OUT, prepare
from trio_scene import ALL

FROZEN = "4d3587fa1a119f776f40429449f3781e8dc32c65150f66458d000950c94ea905"


def test_cross():
    assert CROSS in FULL and CROSS in TRIO_DISTRIBUTIONS
    sets = set()
    for seed in range(64):
        batch = cases(seed, CROSS)
        labels = sorted(label for label, count in batch if count == 4)
        assert len(batch) == len(labels) == len(set(labels)) == 10
        assert labels[:6] == list(range(6))
        assert set(labels[6:]) <= set(range(12, 18))
        assert batch == cases(seed, CROSS)
        sets.add(tuple(labels))
    assert len(sets) > 1


@pytest.fixture(scope="module")
def network():
    prepare()
    weights = OUT / "k62.pt"
    if not weights.exists():
        pytest.skip("install the combined grip checkpoint")
    assert checksum(weights) == FROZEN
    return load(weights)


@torch.inference_mode()
def test_act_unchanged_except_recognition(network):
    original = torch.load(
        OUT / "k62.pt", weights_only=True, map_location="cpu", mmap=True
    )["base"]
    for k, v in original.items():
        key = k.replace("act.", "act.core.", 1) if k.startswith("act.") else k
        key = key.replace("core.contact.read.", "core.contact.read.general.")
        torch.testing.assert_close(network.state_dict()[key], v, rtol=0, atol=0)
    assert list(inspect.signature(network.act.forward).parameters) == [
        "wrist",
        "q",
        "goal",
        "hidden",
    ]


@torch.inference_mode()
def test_goal_part_and_contact(network):
    act = network.act
    x = torch.linspace(-1, 1, 1176)[None].repeat(12, 1)
    g = torch.zeros(12, 27)
    g[:, :4] = torch.eye(4).repeat(3, 1)
    g[:, 24:] = torch.eye(3).repeat_interleave(4, 0)
    bank = act.references(g)
    torch.testing.assert_close(bank, act.memory.flatten(0, 1), rtol=0, atol=0)
    read = act.core.contact.read
    value = torch.func.functional_call(read, {"bank": bank}, (x,))
    terms = read.general(x)
    keys = feature(x[:, :588].reshape(-1, 3, 196), read.reliability)
    printed = 48 * torch.einsum("bod,bd->bo", bank[:, :, :1176], keys)
    torch.testing.assert_close(value, terms + printed)
    assert torch.unique(value, dim=0).shape[0] == 12
    assert (value - terms).abs().max() > 0.1


@torch.inference_mode()
def test_rgb_command_path(network):
    rng = np.random.default_rng(4332)
    a, b = torch.tensor(rng.integers(0, 256, size=(2, 240, 320, 3), dtype=np.uint8))
    _, goal, angles, _ = network(
        text_input(ALL[-1]), a, b, torch.zeros(1, 6), network.initial()
    )
    assert goal.shape == (1, 27) and int(goal[:, 24:].argmax()) == 2
    assert angles.shape == (1, 6) and angles.isfinite().all()
