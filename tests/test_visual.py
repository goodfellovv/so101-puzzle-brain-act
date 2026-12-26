"""Neural policy and artwork separation checks, independent of released weights."""

import inspect
from itertools import product

import pytest
import torch
from PIL import Image

from brain_act.closed import Outcome
from brain_act.jigsaw import ContrastPuzzle, RelativePuzzle, Upright
from training.visual_camera import measure
from training.visual_sets import FRUIT, PROBE, development
from training.visual_turns import links, scramble


def test_separated_artwork(tmp_path, monkeypatch):
    assert set(FRUIT["train"]).isdisjoint(FRUIT["validation"])
    assert all(PROBE not in split for split in FRUIT.values())
    monkeypatch.setattr(
        Image, "open", lambda *args: pytest.fail("opened before split check")
    )
    with pytest.raises(ValueError):
        development(("fruit", "fourth"), tmp_path)


def test_refuse_exact_duplicate_under_new_name(tmp_path):
    for name in ("train", "validation"):
        folder = tmp_path / "dogs" / name
        folder.mkdir(parents=True)
        Image.new("RGB", (72, 72), color="blue").save(folder / f"{name}.png")
    with pytest.raises(ValueError, match="Repeated artwork"):
        development(("dogs",), tmp_path)
    Image.new("RGB", (72, 72), color="red").save(folder / "validation.png")
    train, dev, seen = development(("dogs",), tmp_path)
    assert train.shape == dev.shape == (1, 4, 3, 24, 24)
    assert len(seen) == 2


def test_targets_reconstruct_pixels_and_neighbors():
    angles = torch.tensor(list(product(range(4), repeat=4)))
    batch = len(angles)
    original = torch.arange(64).reshape(8, 8)
    tiles = original.reshape(2, 4, 2, 4).transpose(1, 2).reshape(4, 1, 4, 4)
    slots = torch.rand(batch, 4).argsort(1)
    x, y = scramble(tiles[slots], slots, angles)
    assert (y[:, 0] // 4 == 0).all()
    fixed = torch.stack([x.rot90(k, (-2, -1)) for k in range(4)], 2)
    restored = fixed[torch.arange(batch)[:, None], torch.arange(4), y // 4]
    ordered = restored[torch.arange(batch)[:, None], (y % 4).argsort(1)]
    full = ordered.reshape(batch, 2, 2, 4, 4).transpose(2, 3).reshape(batch, 8, 8)
    expected = torch.stack([original.rot90(k) for k in range(4)])[angles[:, 0]]
    assert torch.equal(full, expected)
    adjacency = links(y)
    assert ((adjacency == 16).sum(1) == 8).all()
    i, j = (adjacency != 16).nonzero(as_tuple=True)
    k = adjacency[i, j]
    assert torch.equal(adjacency[i, k], j)
    edges = torch.stack([x.rot90(r, (-2, -1))[..., 0, :] for r in range(4)], 2)
    sides = edges.reshape(batch, 16, 4)
    jump = (sides[i, j] - sides[i, k].flip(-1)).abs()
    assert ((jump == 1) | (jump == 8)).all()


@torch.no_grad()
def test_order_equivariance():
    perm = torch.tensor([0, 3, 1, 2])
    x = torch.rand(3, 4, 3, 24, 24)
    # First crop sets orientation for RelativePuzzle. Other crops are anonymous.
    for model in [Upright(), RelativePuzzle()]:
        torch.testing.assert_close(model(x[:, perm]), model(x)[:, perm])
    model = RelativePuzzle()
    y = x.clone()
    y[:, 2] = y[:, 2].rot90(1, (-2, -1))
    original = model(x).unflatten(-1, (4, 4))
    original[:, 2] = original[:, 2].roll(-1, 1)
    torch.testing.assert_close(model(y).unflatten(-1, (4, 4)), original)


@torch.no_grad()
def test_no_priority_from_cube_index():
    m = Outcome()
    inputs = torch.rand(5, 6, 4, 3)
    hidden = torch.rand(5, 4, 12)
    perm = torch.tensor([2, 3, 1, 0])
    x, a = m(inputs, hidden)
    y, b = m(inputs[:, :, perm], hidden[:, perm])
    torch.testing.assert_close(x[:, :, perm], y[:, :, :4])
    torch.testing.assert_close(x[:, :, 4], y[:, :, 4])
    torch.testing.assert_close(a[:, perm], b)


@torch.no_grad()
def test_rgb_only_and_reference_frame():
    torch.set_num_threads(1)
    m = ContrastPuzzle()
    assert list(inspect.signature(m.forward).parameters) == ["image"]
    rgb = torch.rand(2, 3, 240, 320)
    logits, loc = m(rgb)
    assert logits.shape == (2, 4, 16) and loc.shape == (2, 4, 2)
    assert torch.isfinite(logits).all()
    assert not torch.equal(logits[0], logits[1])
    assert not torch.equal(loc[0], loc[1])


def test_no_partial_credit_for_duplicate_attention():
    frames = torch.zeros(1, 3, 240, 320, dtype=torch.uint8)
    xy = torch.tensor([[[8, 8], [80, 8], [8, 80], [80, 80]]]).float()
    turns = torch.zeros(1, 4, dtype=torch.long)

    def guesses(x):
        assert x.shape == frames.shape
        out = torch.eye(16)[:4].unsqueeze(0)
        return out, xy / 8

    report = measure(guesses, (frames, xy, turns))
    assert report["full"] == 1

    def duplicate(x):
        logits, center = guesses(x)
        center[:, 1] = center[:, 0]
        logits[:, 1] = logits[:, 0]
        return logits, center

    report = measure(duplicate, (frames, xy, turns))
    assert report["distinct"] == report["full"] == report["pieces"] == 0
