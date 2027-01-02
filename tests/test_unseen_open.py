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
