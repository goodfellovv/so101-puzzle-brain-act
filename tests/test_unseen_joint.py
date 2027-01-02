"""Portable command embeddings and the trained corrective head."""

import ast
import inspect
import json
from unittest.mock import patch

import pytest
import torch

from brain_act import phrase_policy
from brain_act.corrective_policy import CorrectiveACT, InvariantPresence, ObservedSquare
from brain_act.neural import text_input
from library_series import frozen
from reference_policy import CommandMemory, load
from reference_setup import names
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.vegetables import MANIFEST, pack
from unseen_setup import install


def test_text_uses_only_torch_and_has_no_decoding_rules():
    tree = ast.parse(inspect.getsource(phrase_policy))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name == "torch" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"torch", "torch.nn"}
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"decode", "find", "lower", "split", "replace"}


def test_phrase_memory_supports_permutation_and_a_gradient():
    with torch.random.fork_rng():
        torch.manual_seed(330551)
        encoder = phrase_policy.ByteAttention()
        commands = ("Собери квадрат.", "Собери круг.", "Собери контур.")
        order = [1, 2, 0]
        x = text_input("Можешь собрать квадрат?") / 128
        a = phrase_policy.LocalPhrases(encoder, names(commands))
        b = phrase_policy.LocalPhrases(encoder, names([commands[i] for i in order]))
        scores = a(x)
        assert scores.shape == (1, 3)
        torch.testing.assert_close(scores[:, order], b(x))
        scores.sum().backward()
        assert encoder.byte.weight.grad.norm() > 0


@pytest.mark.parametrize("version", ["u205", "u272", "u277"])
@torch.inference_mode()
def test_registered_controller(tmp_path, version):
    package = MODELS / f"{version}-package.pt"
    if not package.is_file():
        pytest.skip(f"Install {package.name}")
    prepare()
    tiles, model = tmp_path / "tiles.zip", tmp_path / "model.pt"
    pack(tiles)
    data = torch.load(package, weights_only=True, mmap=True)
    with patch("torch.optim.AdamW", side_effect=AssertionError):
        state = install(data, tiles, MANIFEST)
        torch.save(state, model)
        net = load(model)
    from library_series import UNSEEN

    files = frozen(model, UNSEEN[0], (tiles, MANIFEST))
    assert {
        "brain_act/phrase_policy.py",
        "brain_act/corrective_policy.py",
    } <= files.keys()
    if version == "u205":
        assert not isinstance(net.act, CorrectiveACT)
    else:
        assert isinstance(net.act, CorrectiveACT)
        assert isinstance(net.act.visual, ObservedSquare)
        assert isinstance(net.act.visual.presence, InvariantPresence)
    assert isinstance(
        net.brain.instruction,
        phrase_policy.LocalPhrases if version == "u277" else CommandMemory,
    )
    forms = [text_input(line[1]) for line in json.loads(MANIFEST.read_text())]
    assert torch.equal(
        net.brain.instruction(torch.cat(forms) / 128).argmax(1), torch.arange(12, 18)
    )
    rgb = torch.zeros(240, 320, 3, dtype=torch.uint8)
    _, goal, raw, _ = net(forms[0], rgb, rgb, torch.zeros(1, 6), net.initial())
    assert goal.shape == (1, 27) and torch.equal(goal[:, 24:], torch.eye(3)[2:])
    assert raw.shape == (1, 6) and raw.isfinite().all()
