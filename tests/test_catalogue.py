"""Model boundaries, mixed kit grading and counterfactual control."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from brain_act import catalogue, kit
from brain_act.neural import text_input
from library_scene import COMMANDS, inventory
from library_series import DISTRIBUTIONS, FULL, cases
from training.kit_data import prepare


def test_composition():
    for k in range(2):
        for n in range(5):
            mix = inventory(np.random.default_rng([78291, n, k]), k, n)
            assert len(set(mix)) == len(mix) == 4
            assert np.count_nonzero(mix // 4 == k) == n
    for name in DISTRIBUTIONS:
        first = cases(582201, name)
        assert first == cases(582201, name)
        assert first != cases(582202, name)
        group = range(6) if name == "library-fruits-v1" else range(6, 12)
        assert set(group).issubset({label for label, _ in first})
        assert len(first) == 10
        assert {n for _, n in first} == ({4} if name in FULL else {0, 1, 2, 3})


def test_perception_contract():
    for module in (kit, catalogue):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.Import):
                assert all(x.name == "torch" for x in node.names)
            if isinstance(node, ast.ImportFrom):
                assert node.module.startswith(("torch", "brain_act."))
            if isinstance(node, ast.Attribute):
                assert node.attr not in (
                    "numpy",
                    "tolist",
                    "item",
                    "qpos",
                    "sim",
                    "IK",
                    "atan2",
                    "phase",
                    "time",
                    "step",
                )
    assert list(inspect.signature(kit.KitBrain.forward).parameters) == [
        "self",
        "command",
        "top",
        "memory",
    ]
    assert list(inspect.signature(kit.KitACT.forward).parameters) == [
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    ]


@pytest.fixture(scope="module", params=["k07", "k10", "k22", "k30"])
def policy(request):
    prepare()
    path = Path("checkpoints/library") / f"{request.param}.pt"
    if not path.exists():
        pytest.skip("install the kit checkpoint to test trained outputs")
    return kit.load(path)


@torch.inference_mode()
def test_request_and_placement(policy):
    command = torch.cat([text_input(name) for name in COMMANDS])
    encoded = policy.brain.instruction(command / 128).argmax(-1)
    assert torch.equal(encoded, torch.arange(12))
    for k in range(4):
        query = torch.cat([torch.eye(12)[encoded], torch.eye(4)[[k]].expand(12, -1)], 1)
        fields = policy.brain.goal(query).split([6, 4, 4], -1)
        assert torch.equal(fields[0].argmax(1), torch.arange(12) % 6)
        assert (fields[1].argmax(1) == 0).all()
        assert (fields[2].argmax(1) == k).all()


@torch.inference_mode()
def test_partial_stop_and_repair(policy):
    inp = torch.zeros(16, 3, 4, 4)
    availability = ((torch.arange(16)[:, None] >> torch.arange(4)) % 2).float()
    inp[:, :, :, 3] = availability[:, None]
    inp[:, 1:, :, 0] = availability[:, None]
    broken = availability.argmax(1)
    inp[torch.arange(16), 2, broken, 0] = 0
    chosen = policy.brain.outcome(inp, torch.zeros(16, 4, 12))[0].argmax(-1)
    assert (chosen[0] == 4).all()
    assert (chosen[:, 1] == 4).all()
    assert torch.equal(chosen[1:, 2], broken[1:])


@torch.inference_mode()
def test_classification_is_permutation_invariant(policy):
    m = policy.brain.inventory
    signal = torch.randn(4, 28, 8, 6)
    a, b = m.decode(signal)
    c, d = m.decode(signal[:, torch.randperm(28)])
    torch.testing.assert_close(a, c)
    torch.testing.assert_close(b, d)
    order = torch.tensor([1, 0, 3, 2, 6, 5, 4, 7])
    c, d = m.decode(signal[:, :, order])
    torch.testing.assert_close(a.flatten(1)[:, order], c.flatten(1))
    torch.testing.assert_close(b, d)


@torch.inference_mode()
def test_visibility_attention_with_empty_and_live_memory():
    view = catalogue.VisibleAttention()
    torch.nn.init.normal_(view.keys)
    for count in (0, 1):
        rgb = torch.rand(count, 3, 160, 160)
        centers = torch.ones(count, 28, 2) * 80
        y = view(rgb, centers)
        assert y.shape == (count, 28, 8, 24)
        assert torch.isfinite(y).all()


@torch.inference_mode()
def test_context_inventory_invariant_to_fragment_order():
    model = catalogue.ContextInventory()
    x = torch.randn(6, 28, 8, 6)
    p, n = model.decode(x)
    perm = torch.tensor([2, 0, 3, 1, 7, 5, 4, 6])
    pp, nn = model.decode(x[:, torch.randperm(28)][:, :, perm])
    torch.testing.assert_close(p.flatten(1)[:, perm], pp.flatten(1))
    torch.testing.assert_close(n, nn)
