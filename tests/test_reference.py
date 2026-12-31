"""Printed enrolment does not call an optimiser or expose any scene state to inference."""

import ast
import inspect
import json
from pathlib import Path

import pytest
import torch

import reference_policy as policy
from brain_act.neural import text_input
from library_scene import ROOT
from reference_setup import BASES, MANIFEST, card, names, register
from training.kit_data import OUT, prepare
from training.trio_reference import held, prints
from trio_scene import ALL


def test_source_contract():
    for node in ast.walk(ast.parse(inspect.getsource(policy))):
        if isinstance(node, ast.Import):
            assert all(x.name == "torch" for x in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module.startswith(("torch", "brain_act."))
        if isinstance(node, ast.Attribute):
            assert node.attr not in (
                "sim",
                "qpos",
                "numpy",
                "tolist",
                "atan2",
                "phase",
                "time",
                "step",
            )
    assert list(inspect.signature(policy.PrintedACT.forward).parameters) == [
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    ]
    assert "k39" not in BASES


def test_registration_rejects_ambiguous_names():
    with pytest.raises(ValueError):
        names(["Собери зайца.", "собери зайца."])
    with pytest.raises(ValueError):
        names(["я" * 49])
    with pytest.raises(ValueError):
        card(Path("absent.zip"), [["один", "Собери."]] * 6)


@pytest.fixture(scope="module")
def installed():
    prepare()
    if not (OUT / "k56.pt").is_file():
        pytest.skip("install the reference policy")
    return policy.load(OUT / "k56.pt")


@torch.inference_mode()
def test_print_order_and_registration(installed):
    archive = ROOT / "dogs.zip"
    if not all((OUT / (k + ".pt")).exists() for k in BASES) or not archive.is_file():
        pytest.skip("install the frozen source modules and art")
    extra, commands = card(archive, json.loads(MANIFEST.read_text()))
    assert commands == ALL[-6:]
    if (ROOT / "trio/textures/dog_0.png").is_file():
        torch.testing.assert_close(extra, prints(2), rtol=0, atol=0)
    rebuilt = policy.build(register([(archive, MANIFEST)]))
    torch.testing.assert_close(
        rebuilt.state_dict(), installed.state_dict(), rtol=0, atol=0
    )


@torch.inference_mode()
def test_commands_and_fields(installed):
    b = installed.brain
    forms = torch.cat(
        [text_input(s) for t in ALL for s in (t, t[:-1], t.lower(), t.lower()[:-1])]
    )
    idx = b.instruction(forms / 128).argmax(-1)
    assert torch.equal(idx, torch.arange(18).repeat_interleave(4))
    a, p = torch.cartesian_prod(torch.arange(18), torch.arange(4)).T
    query = torch.cat([torch.eye(18)[a], torch.eye(4)[p]], 1)
    side, turn, cell = b.goal(query).split((6, 4, 4), -1)
    assert torch.equal(side.argmax(-1), a % 6)
    assert torch.equal(cell.argmax(-1), p)
    assert (turn.argmax(-1) == 0).all()


@torch.inference_mode()
def test_network_input_and_active_pickup(installed):
    cmd = text_input(ALL[-1])
    rgb = torch.zeros(240, 320, 3, dtype=torch.uint8)
    _event, g, command, _state = installed(
        cmd, rgb, rgb, torch.zeros(1, 6), installed.initial()
    )
    assert command.isfinite().all() and command.shape == (1, 6)
    assert g.shape == (1, 27) and g[0, 26] == 1
    out = installed.act.core.pickup(
        torch.zeros(1, 2, 3, 240, 320),
        torch.eye(4)[:1],
        torch.eye(6)[:1],
        torch.zeros(1, 6),
        torch.eye(3)[2:],
    )
    assert all(v.isfinite().all() for v in out)


@torch.inference_mode()
def test_grip_conditioned_only_on_requested_part(installed):
    if not (ROOT / "dogs-held-1.pt").exists():
        pytest.skip("requires independent in-hand data")
    act = installed.act
    for new in [False, True]:
        obs, fragment, answer = held(True, new)
        identity = fragment + int(new) * 8
        chunks = []
        for x, ids in zip(obs.split(24), identity.split(24), strict=True):
            goals = torch.zeros(len(x), 27)
            goals[:, :4] = torch.eye(4)[ids % 4]
            goals[:, 24:] = torch.eye(3)[ids // 4]
            keys = act.references(goals)
            y = torch.func.functional_call(
                act.core.contact.read, {"bank": keys}, (x.flatten(1),)
            )
            chunks.append(y.argmax(-1))
        correct = torch.cat(chunks) == answer
        for kit in sorted(set((identity // 4).tolist())):
            use = identity // 4 == kit
            print("held", kit, int(correct[use].sum()), int(use.sum()))
            assert correct[use].float().mean() >= 0.98
