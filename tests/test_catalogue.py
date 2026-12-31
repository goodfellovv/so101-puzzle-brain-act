"""Model boundaries, mixed kit grading and counterfactual control."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

import grip_fusion
import reference_policy
from brain_act import catalogue, kit
from brain_act.neural import text_input
from library_scene import COMMANDS, inventory
from library_series import CROSS, DISTRIBUTIONS, FULL, TRIO_DISTRIBUTIONS, cases
from training.kit_data import prepare
from trio_scene import ALL, mix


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
        by_kit = [sum(label // 6 == k for label, _ in first) for k in range(3)]
        if name == CROSS:
            group = range(6)
            assert by_kit == [6, 0, 4]
            assert len({label for label, _ in first}) == 10
        elif name in TRIO_DISTRIBUTIONS:
            group = range(12, 18)
            assert by_kit == [2, 2, 6]
        assert set(group).issubset({label for label, _ in first})
        assert len(first) == 10
        assert {n for _, n in first} == ({4} if name in FULL else {0, 1, 2, 3})


def test_perception_contract():
    # Inspect the two standalone neural modules as well as their callers.
    imports = {
        (kit, grip_fusion.__name__): {"build"},
        (grip_fusion, reference_policy.__name__): {"PrintedACT", "feature"},
    }
    for module in (kit, catalogue, grip_fusion, reference_policy):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if isinstance(node, ast.Import):
                assert all(x.name == "torch" for x in node.names)
            if isinstance(node, ast.ImportFrom) and not node.module.startswith(
                ("torch", "brain_act.")
            ):
                assert {x.name for x in node.names} == imports[(module, node.module)]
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


@pytest.fixture(
    scope="module", params=["k07", "k10", "k22", "k30", "k34", "k36", "k39"]
)
def policy(request):
    prepare()
    path = Path("checkpoints/library") / f"{request.param}.pt"
    if not path.exists():
        pytest.skip("install the kit checkpoint to test trained outputs")
    return kit.load(path)


@torch.inference_mode()
def test_request_and_placement(policy):
    n = policy.brain.board.prototype.shape[1]
    command = torch.cat([text_input(name) for name in ALL[:n]])
    encoded = policy.brain.instruction(command / 128).argmax(-1)
    assert torch.equal(encoded, torch.arange(n))
    for k in range(4):
        query = torch.cat([torch.eye(n)[encoded], torch.eye(4)[[k]].expand(n, -1)], 1)
        fields = policy.brain.goal(query).split([6, 4, 4], -1)
        assert torch.equal(fields[0].argmax(1), torch.arange(n) % 6)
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


def test_three_collections_and_dog_commands():
    assert ALL[:12] == COMMANDS and len(set(ALL)) == 18
    assert ALL[-6] == "Собери корги." and ALL[-1] == "Собери хаски."
    for kit_id in range(3):
        for count in range(5):
            bodies = mix(np.random.default_rng([kit_id, count, 456]), kit_id, count)
            assert len(set(bodies)) == 4
            assert np.count_nonzero(bodies // 4 == kit_id) == count
            assert np.all((0 <= bodies) & (bodies < 12))


@torch.inference_mode()
def test_three_way_evidence_and_live_frame(policy):
    n = policy.brain.board.prototype.shape[1] // 6
    m = policy.brain.inventory
    a = torch.randn(2, 28, 4 * n, 6)
    p, c = m.decode(a)
    assert p.shape == (2, n, 4) and c.shape == (2, n, 5)
    frame = torch.zeros(240, 320, 3, dtype=torch.uint8)
    state = policy.initial()
    for _ in range(2):
        _event, goal, command, state = policy(
            text_input(ALL[6 * n - 1]), frame, frame, torch.zeros(1, 6), state
        )
        assert goal.shape == (1, 24 + n) and int(goal[0, 24:].argmax()) == n - 1
        assert torch.isfinite(command).all() and command.shape == (1, 6)
