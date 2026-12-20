"""Sensor perturbations must not change the physics or supply labels to the policy."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from evaluate import distribution_spec, lighting_plan
from robust_scene import Rig, sample


def test_protocol_and_conditions():
    spec = distribution_spec("robust-v1")[1]
    assert spec["required"] == 7
    plan = lighting_plan("robust-v1", 87123, 10)
    assert plan == lighting_plan("robust-v1", 87123, 10)
    assert plan != lighting_plan("robust-v1", 87124, 10)
    for spec in plan["conditions"]:
        assert 0.75 <= spec["brightness"] <= 1.20
        assert np.all(np.abs(spec["tilt"]) <= [[1.5, 1.5, 3], [2.5, 2.5, 3]])
        assert abs(spec["azimuth"]) <= 30
    assert lighting_plan("neural-v1", 87123, 10) == {}


def test_both_images_change_without_dynamics_changes():
    from pixel_layout import layout
    from pixel_render import PixelSim

    s = PixelSim()
    try:
        layout(s, 864765, 1, "груша")
        rig = Rig(s)
        initial = s.frames()
        q = s.data.qpos.copy()
        ctrl = s.data.ctrl.copy()
        s.advance(telemetry=False)
        after = s.data.qpos.copy()
        for mode in ("light", "camera", "both", "clean"):
            layout(s, 864765, 1, "груша")
            rig.apply(sample(67291, 4, mode))
            np.testing.assert_array_equal(q, s.data.qpos)
            np.testing.assert_array_equal(ctrl, s.data.ctrl)
            for name, rgb in s.frames().items():
                assert np.array_equal(initial[name], rgb) == (mode == "clean")
            s.advance(telemetry=False)
            np.testing.assert_array_equal(after, s.data.qpos)
    finally:
        s.close()


def test_no_scene_inputs():
    pytest.importorskip("torch")
    from brain_act import adapted

    parsed = ast.parse(inspect.getsource(adapted))
    imports = {
        a.name for n in ast.walk(parsed) if isinstance(n, ast.Import) for a in n.names
    }
    imports.update(n.module for n in ast.walk(parsed) if isinstance(n, ast.ImportFrom))
    assert imports == {"torch", "torch.nn", "brain_act.neural"}
    assert not any(
        isinstance(n, (ast.If, ast.IfExp, ast.While, ast.Match, ast.Pow))
        for n in ast.walk(parsed)
    )
    assert list(inspect.signature(adapted.FlexibleBrain.forward).parameters) == [
        "self",
        "command",
        "top",
        "history",
    ]
    assert list(inspect.signature(adapted.FlexibleACT.forward).parameters) == [
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    ]


def test_calibration_memory_and_current_rgb():
    torch = pytest.importorskip("torch")
    from brain_act import adapted
    from brain_act.neural import text_input
    from task import COMMANDS

    weights = Path("checkpoints/robust/policy.pt")
    if not weights.exists():
        pytest.skip("Install the adapted checkpoint")
    torch.set_num_threads(1)
    net = adapted.load(weights)
    q = torch.zeros(1, 6)
    cmd = text_input(COMMANDS["яблоко"])
    frame = torch.full((240, 320, 3), 180, dtype=torch.uint8)
    with torch.inference_mode():
        _, _, _, before = net(cmd, frame, frame, q, net.initial())
        _, _, _, after = net(cmd, frame // 2, frame // 2, q, before)
        for k, m in enumerate([net.brain, net.act]):
            assert torch.equal(before[k][-1], after[k][-1])
            assert before[k][-1][0, -1] == 1
            r = frame.permute(2, 0, 1)[None].float() / 255
            a = m.adapt(r, before[k][-1])[0]
            b = m.adapt(r / 2, before[k][-1])[0]
            assert not torch.equal(a, b)
