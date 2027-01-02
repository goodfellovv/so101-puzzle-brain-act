"""Portable invariants for the unknown option and incremental registration."""

import copy

import pytest
import torch

from brain_act.neural import text_input
from brain_act.phrase_policy import ByteAttention
from brain_act.ranked_request import GroupRequest, RequestAlignment
from library_scene import COMMANDS
from reference_setup import names
from unseen_catalogue import extend


def test_open_text_batch_gradient_and_order():
    with torch.random.fork_rng():
        torch.manual_seed(44289)
        labels = ("Собери липу.", "Собери каштан.", "Собери сосну.")
        x = (
            torch.cat([text_input(s) for s in ("Можешь собрать липу?", "Собери ель.")])
            / 128
        )
        encoder, judge = ByteAttention(), RequestAlignment()
        original = GroupRequest(encoder, names(labels), judge)
        order = [1, 2, 0]
        other = GroupRequest(encoder, names([labels[i] for i in order]), judge)
        batch = original(x)
        assert batch.shape == (2, 4)
        torch.testing.assert_close(batch, torch.cat([original(s) for s in x.split(1)]))
        torch.testing.assert_close(batch[:, [*order, 3]], other(x))
        batch.sum().backward()
        for param in (
            encoder.byte.weight,
            judge.byte.weight,
            judge.salience.weight,
            judge.position,
        ):
            assert param.grad is not None and param.grad.norm() > 0


def example(label):
    src = {"archive": str(label), "card": str(label)}
    images = torch.zeros(72, 1)
    images[48:] = label
    titles = tuple(f"Собери дерево {label} {i}." for i in range(6))
    return {
        "sources": src,
        "names": names(COMMANDS + titles),
        "top": images,
        "hand": images.clone(),
        "grip": images[::24],
        "prototypes": images[::4].T,
        "goal": {"weight": torch.arange(22)[None]},
        "common": torch.ones(5),
    }


def test_append_associative_and_inputs_unmodified():
    a, b, c = map(example, (1, 2, 3))
    original = copy.deepcopy(a)
    x = extend(extend(a, b), c)
    y = extend(a, extend(b, c))
    assert x.pop("sources") == y.pop("sources") == [v["sources"] for v in (a, b, c)]
    torch.testing.assert_close(x, y, atol=0, rtol=0)
    assert a.pop("sources") == original.pop("sources")
    torch.testing.assert_close(a, original, atol=0, rtol=0)
    assert x["top"][::24].flatten().tolist() == [0, 0, 1, 2, 3]
    assert x["prototypes"].shape == (1, 30)
    assert x["goal"]["weight"][0, -4:].tolist() == [18, 19, 20, 21]


@torch.inference_mode()
def test_reject_conflicts_and_incompatible_sources():
    a, b = map(example, (1, 2))
    with pytest.raises(ValueError, match="Conflicting"):
        extend(extend(a, b), b)
    b["common"][0] = 2
    with pytest.raises(ValueError, match="Different"):
        extend(a, b)
    b["common"][0] = 1
    b["top"] = b["top"][1:]
    with pytest.raises(ValueError, match="top"):
        extend(a, b)
    x = extend(a, example(2))
    x["goal"]["weight"][0, 18] = -1
    with pytest.raises(ValueError, match="goal"):
        extend(x, example(3))


def test_shared_names_need_different_cards_and_a_trained_binding():
    from brain_act.name_evidence import NameEvidence, PictureBinding

    a, b = map(example, (1, 2))
    b["names"][48:52] = a["names"][52:56]
    with pytest.raises(ValueError, match="Conflicting"):
        extend(a, b)
    weights = NameEvidence().state_dict()
    with pytest.raises(ValueError, match="same artwork"):
        extend(a, a, binding=weights)
    merged = extend(a, b, binding=weights)
    layer = PictureBinding(merged["names"], merged["binding"])
    assert torch.equal(layer.aliases[13], layer.aliases[18])
    assert layer.aliases[13].nonzero().flatten().tolist() == [13, 18]
    assert layer.aliases[12].nonzero().flatten().tolist() == [12]
    assert "binding" not in a and "binding" not in b
    c = example(3)
    c["names"][60] = a["names"][52]
    with pytest.raises(ValueError, match="overlapping"):
        extend(merged, c)


def test_visual_binding_is_equivariant_and_differentiable():
    from brain_act.name_evidence import NameEvidence, PictureBinding

    with torch.random.fork_rng():
        torch.manual_seed(31948)
        labels = [example(k)["names"][48:] for k in range(3)]
        labels[1][:4] = labels[0][12:16]
        texts = torch.stack(labels)
        weights = NameEvidence().state_dict()
        a = PictureBinding(texts.flatten(0, 1), weights)
        order = [2, 0, 1]
        b = PictureBinding(texts[order].flatten(0, 1), weights)
        keys = torch.eye(18)[[3, 6, 9, 16]]
        visual = torch.rand(4, 3, 4, requires_grad=True)
        out = a(keys, visual)
        changed = b(keys.unflatten(-1, (3, 6))[:, order].flatten(1), visual[:, order])
        cols = torch.arange(18).view(3, 6)[order].flatten().tolist()
        torch.testing.assert_close(changed, out[:, [*cols, 18]])
        torch.testing.assert_close(out[0], a(keys[1:2], visual[0:1])[0])
        out.square().sum().backward()
        assert visual.grad.norm() > 0
        assert all(p.grad is not None and p.grad.norm() > 0 for p in a.parameters())
