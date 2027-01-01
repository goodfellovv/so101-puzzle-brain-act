"""A kit new to optimization can be installed and audited using only public assets."""

import ast
import inspect
import json
from unittest.mock import patch

import pytest
import torch

from brain_act import (
    availability,
    boundary,
    comparison,
    detail,
    fragment,
    membership,
    placement,
    pointing,
    reliability,
    resistance,
    unseen,
)
from brain_act.neural import text_input
from evaluate import evaluate
from library_series import FRUITS, REGISTERED, UNSEEN, cases
from reference_policy import build
from reference_scene import stage
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.vegetables import MANIFEST, pack
from unseen_setup import install


def test_new_schedules(tmp_path):
    for d in UNSEEN:
        jobs = cases(3773, d)
        assert len(jobs) == 10 and jobs != cases(3774, d)
        assert jobs == cases(3773, d)
        assert {k for k, _ in jobs} == set(range(12, 18))
        assert {n for _, n in jobs} == ({4} if d == UNSEEN[0] else {0, 1, 2, 3})
    wrong = tmp_path / "checkpoint"
    wrong.write_text("invalid")
    with pytest.raises(ValueError, match="--kit"):
        evaluate("reference_policy:load", wrong, distribution=UNSEEN[0])


def test_scene_without_private_kits(tmp_path):
    archive = tmp_path / "tiles.zip"
    pack(archive)
    with patch("reference_scene.ROOT", tmp_path / "absent"):
        xml = stage(tmp_path, archive, MANIFEST, public=True)
    assert xml.is_file() and len(list((tmp_path / "textures").glob("*.png"))) == 72


def test_no_geometry_or_external_measurements():
    for mod in (
        unseen,
        placement,
        detail,
        pointing,
        availability,
        fragment,
        boundary,
        reliability,
        resistance,
        comparison,
        membership,
    ):
        for node in ast.walk(ast.parse(inspect.getsource(mod))):
            if isinstance(node, ast.Attribute):
                assert node.attr not in {
                    "qpos",
                    "sim",
                    "IK",
                    "atan2",
                    "numpy",
                    "tolist",
                    "phase",
                    "time",
                    "step",
                }
            if isinstance(node, ast.Import):
                assert all(n.name in ("torch", "grip_fusion") for n in node.names)


@pytest.mark.parametrize(
    "version", ["u14", "u22", "u43", "u44", "u58", "u78", "u99", "u120", "u126", "u137"]
)
@torch.inference_mode()
def test_register_kit_without_private_art(tmp_path, version):
    path = MODELS / f"{version}-package.pt"
    if not path.is_file():
        pytest.skip("install the portable package")
    prepare()
    tiles = tmp_path / "tiles.zip"
    pack(tiles)
    data = torch.load(path, weights_only=True, mmap=True)
    assert data["core"]["grip"].size(0) == 2
    with (
        patch("torch.optim.AdamW", side_effect=AssertionError),
        patch("unseen_setup.ROOT", tmp_path / "absent"),
    ):
        state = install(data, tiles, MANIFEST)
    net = build(state)
    assert isinstance(net.brain.view, detail.DetailView) == (version != "u14")
    assert isinstance(net.act.focus, pointing.ContextFocus) == (
        version in ("u43", "u44", "u58", "u78", "u99", "u120", "u126", "u137")
    )
    assert isinstance(net.act.attention.propose, boundary.Margin) == (
        version in ("u58", "u78", "u99", "u120", "u126", "u137")
    )
    assert isinstance(net.brain.board.verify.judge, reliability.Mixture) == (
        version in ("u78", "u99", "u120", "u126", "u137")
    )
    assert hasattr(net.act, "history") == (version in ("u99", "u120", "u126", "u137"))
    assert isinstance(net.act.attention, comparison.ComparativeView) == (
        version in ("u120", "u126", "u137")
    )
    if version in ("u99", "u120", "u126", "u137"):
        assert isinstance(net.act.history, resistance.History)
        assert isinstance(net.act.revision, resistance.Revision)
        assert net.act.initial()[3].shape == (1, 18)
    assert isinstance(net.brain.inventory, detail.FragmentHead) == (
        "fragment" in data["core"]
    )
    assert hasattr(net.act, "approval") == ("visibility" in data["core"])
    commands = [text_input(x[1]) for x in json.loads(MANIFEST.read_text())]
    assert torch.equal(
        net.brain.instruction(torch.cat(commands) / 128).argmax(-1),
        torch.arange(12, 18),
    )
    rgb = torch.zeros(240, 320, 3, dtype=torch.uint8)
    _, goal, raw, _ = net(commands[0], rgb, rgb, torch.zeros(1, 6), net.initial())
    assert goal.shape == (1, 27) and torch.equal(goal[:, 24:], torch.eye(3)[2:])
    assert raw.shape == (1, 6) and raw.isfinite().all()


@torch.inference_mode()
def test_inventory_update_keeps_act_and_verifier():
    paths = [MODELS / f"{v}-package.pt" for v in ("u14", "u22")]
    if not all(p.is_file() for p in paths):
        pytest.skip("install both portable packages for the cross-version check")
    a, b = [torch.load(p, weights_only=True, mmap=True) for p in paths]
    assert set(b["core"]) - set(a["core"]) == {"field", "detail"}
    assert b["core"]["field"].shape == (4, 75, 81, 2)
    for k in ("side", "projections"):
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)
    for key in (
        "base",
        "grip",
        "verifier",
        "focus",
        "reliability",
        "hand",
        "top",
        "prototypes",
    ):
        torch.testing.assert_close(a["core"][key], b["core"][key], rtol=0, atol=0)


def test_registered_fruit_control():
    assert FRUITS in REGISTERED and FRUITS not in UNSEEN
    for seed in range(128):
        jobs = cases(seed, FRUITS)
        assert [[k + 12, n] for k, n in jobs] == cases(seed, UNSEEN[0])
        assert len(jobs) == 10
        assert {k for k, _ in jobs} == set(range(6))
        assert all(n == 4 for _, n in jobs)


@torch.inference_mode()
def test_spatial_features_are_inside_act():
    path = MODELS / "u43-package.pt"
    if not path.is_file():
        pytest.skip("install the contextual focus weights")
    from reference_policy import Focus

    prepare()
    state = torch.load(path, weights_only=True, mmap=True)["core"]
    base = Focus()
    base.load_state_dict(state["focus"], assign=True)
    context = pointing.ContextFocus(base, state["context_focus"]).eval()
    query = torch.tensor([[42.0, 76.0, 0.6, 0.8], [111.0, 50.0, 0.6, 0.8]])
    x = torch.linspace(-1, 1, 3 * 32 * 32).view(1, 3, 32, 32).expand(2, -1, -1, -1)
    before = base(x, query)
    torch.testing.assert_close(before, base(x, query[:, 2:]), rtol=0, atol=0)
    result = context(x, query)
    assert result.shape == (2, 4) and result.isfinite().all()
    assert not torch.equal(result[0], result[1])
    assert not torch.equal(result, context(x.flip(-2), query))


def test_overlap_retains_other_predictions_and_pixel_gradient():
    with torch.random.fork_rng():
        torch.manual_seed(1276)
        encoder = torch.nn.Conv2d(3, 5, kernel_size=28, stride=4)
        head = boundary.Margin(encoder, boundary.Boundary())
        pixels = torch.randn(2, 3, 44, 44, requires_grad=True)
        fused = head(pixels)
        original = encoder(pixels)
        assert fused.shape == original.shape
        torch.testing.assert_close(fused[..., 1:], original[..., 1:], rtol=0, atol=1e-6)
        fused[..., 0].sum().backward()
        assert pixels.grad[..., :2].abs().sum() > 0
        assert pixels.grad[..., 28:].abs().sum() == 0


@torch.inference_mode()
def test_extended_wrist_only_changes_the_wrist():
    paths = [MODELS / f"{v}-package.pt" for v in ("u43", "u58")]
    if not all(p.is_file() for p in paths):
        pytest.skip("install both packages for the cross-version check")
    a, b = [torch.load(p, weights_only=True, mmap=True) for p in paths]
    margin = b["core"].pop("margin")
    boundary.Boundary().load_state_dict(margin)
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.inference_mode()
def test_calibrated_verification_only_changes_the_judge():
    paths = [MODELS / f"{v}-package.pt" for v in ("u58", "u78")]
    if not all(p.is_file() for p in paths):
        pytest.skip("install both packages for the cross-version check")
    a, b = [torch.load(p, weights_only=True, mmap=True) for p in paths]
    reliability.Relations().load_state_dict(b["core"].pop("relations"))
    reliability.Reliability().load_state_dict(b["core"].pop("calibration"))
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.inference_mode()
def test_resistance_only_changes_act_feedback():
    paths = [MODELS / f"{v}-package.pt" for v in ("u78", "u99")]
    if not all(p.is_file() for p in paths):
        pytest.skip("install both packages for the cross-version check")
    a, b = [torch.load(p, weights_only=True, mmap=True) for p in paths]
    resistance.History().load_state_dict(b["core"].pop("resistance"))
    resistance.Revision().load_state_dict(b["core"].pop("revision"))
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.inference_mode()
def test_only_wrist_comparison_weights_changed():
    paths = [MODELS / f"{v}-package.pt" for v in ("u99", "u120")]
    if not all(p.is_file() for p in paths):
        pytest.skip("install U99 and U120 to compare them")
    a, b = [torch.load(p, weights_only=True, mmap=True) for p in paths]
    comparison.Comparison().load_state_dict(b["core"].pop("comparison"))
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@torch.inference_mode()
def test_order_independent_wrist_assignment():
    prepare()
    g = torch.Generator().manual_seed(9712690)
    B, K = 2, 5

    def random(*shape):
        return torch.randn(*shape, generator=g)

    heat = random(B, 28, 5)
    keys = random(B, 28, 2)
    raw = random(B, 28, K * 4, 24)
    details = random(B, 4, K * 4, 48)
    prior = random(B, K * 4, 28).softmax(-1)
    net = comparison.ComparativeView(
        torch.nn.Identity(), comparison.Comparison(), torch.empty(0)
    )

    def run(index):
        return net.revise(
            prior[:, index], raw[:, :, index], details[:, :, index], heat, keys
        )

    ix = torch.arange(K * 4)
    reference = run(ix)
    order = ix.reshape(K, 4)[[4, 3, 1, 2, 0]][:, [1, 3, 2, 0]].flatten()
    torch.testing.assert_close(reference[:, order], run(order))
    torch.testing.assert_close(reference[:, 4:8], run(ix[4:8]))
    torch.testing.assert_close(reference.sum(-1), torch.ones(B, K * 4))
