"""Portable enrollment invariants, independent of the two owner-supplied ZIPs."""

import json
from pathlib import Path

import pytest
import torch

from brain_act.neural import text_input
from library_scene import COMMANDS
from reference_policy import build
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.vegetables import MANIFEST, pack, pack_sheet
from unseen_catalogue import compile_cards
from unseen_setup import install


@pytest.fixture
def package():
    prepare()
    path = MODELS / "u43-package.pt"
    if not path.exists():
        pytest.skip("install the portable U43 package")
    return torch.load(path, weights_only=True, mmap=True)


def test_one_card_or_duplicate(tmp_path, package):
    archive = tmp_path / "vegetables.zip"
    pack(archive)
    kit = (archive, MANIFEST)
    one = install(package, *kit)
    multi = compile_cards(package, [kit])
    for key in ("top", "hand", "names", "prototypes", "grip"):
        assert torch.equal(one[key], multi[key])
    with pytest.raises(ValueError, match="Conflicting"):
        compile_cards(package, [kit, kit])
    with pytest.raises(ValueError, match="at least one"):
        compile_cards(package, [])


@torch.inference_mode()
def test_two_added_cards(tmp_path, package):
    transport = Path("experiments/unseen/cards/transport.json")
    first = tmp_path / "vegetables.zip"
    second = tmp_path / "transport.zip"
    pack(first)
    pack_sheet(transport.with_suffix(".png"), transport, second)
    pairs = [(first, MANIFEST), (second, transport)]
    state = compile_cards(package, pairs)
    net = build(state)
    commands = list(COMMANDS) + [
        text for _, p in pairs for _, text in json.loads(p.read_text())
    ]
    text = torch.cat([text_input(v) for v in commands])
    assert len(text) == 24
    assert torch.equal(net.brain.instruction(text / 128).argmax(-1), torch.arange(24))
    assert net.act.memory.size(0) == 4
    prompt = torch.eye(24).repeat_interleave(4, 0)
    part = torch.eye(4).repeat(24, 1)
    side, yaw, cell = net.brain.goal(torch.cat([prompt, part], 1)).split([6, 4, 4], 1)
    assert torch.equal(side.argmax(-1), torch.arange(24).repeat_interleave(4) % 6)
    assert not yaw.argmax(-1).any()
    assert torch.equal(cell.argmax(-1), part.argmax(-1))
    for k, card in enumerate(pairs, 2):
        single = install(package, *card)
        assert torch.equal(state["grip"][k], single["grip"][-1])
        assert torch.equal(
            state["prototypes"][:, k * 6 : k * 6 + 6], single["prototypes"][:, -6:]
        )
        for name in ("top", "hand"):
            assert torch.equal(state[name][k * 24 : k * 24 + 24], single[name][-24:])
