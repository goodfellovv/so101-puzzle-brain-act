"""Contract checks for the two neural networks and the one-tick control loop."""

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from evaluate import distribution_spec


def test_protocol():
    from pixel_layout import layout

    arrange, spec = distribution_spec("neural-v1")
    assert arrange is layout
    assert spec["top_hz"] == spec["wrist_hz"] == 30
    assert spec["required"] == 7


def test_no_external_action_or_visual_geometry_in_policy():
    pytest.importorskip("torch")
    import brain_act.neural as n

    code = ast.parse(inspect.getsource(n))
    imports = {
        i.name for k in ast.walk(code) if isinstance(k, ast.Import) for i in k.names
    }
    imports.update(k.module for k in ast.walk(code) if isinstance(k, ast.ImportFrom))
    assert imports == {"torch", "torch.nn"}
    assert not any(
        isinstance(k, (ast.If, ast.IfExp, ast.While, ast.Mod, ast.Pow, ast.Match))
        for k in ast.walk(code)
    )
    forbidden = {
        "sin",
        "cos",
        "sqrt",
        "atan",
        "atan2",
        "tan",
        "pow",
        "hypot",
        "norm",
        "numpy",
        "item",
        "tolist",
        "interpolate",
    }
    assert not any(
        isinstance(k, ast.Attribute) and k.attr in forbidden for k in ast.walk(code)
    )
    assert list(inspect.signature(n.Brain.forward).parameters) == [
        "self",
        "command",
        "top",
        "history",
    ]
    assert list(inspect.signature(n.NeuralACT.forward).parameters) == [
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    ]


def test_bad_policy_is_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    from brain_act.neural import Controller
    from neural_trial import run_trial
    from sim import Sim

    class Wrong(Controller):
        def forward(self, *args):
            event, goal, u, state = super().forward(*args)
            return event, goal, u + 0.01, state

    torch.set_num_threads(1)
    s = Sim(render=False)
    try:
        s.reset("scatter_0")
        s.frames = lambda keys: {key: np.zeros((240, 320, 3), np.uint8) for key in keys}
        with pytest.raises(ValueError, match="Invalid RGB"):
            run_trial(s, Wrong().eval(), "вишня", tmp_path / "wrong.npz", ticks=1)
    finally:
        s.close()


def test_from_frames_through_brain_and_act():
    torch = pytest.importorskip("torch")
    from brain_act.neural import EVENTS, initial, load, text_input
    from pixel_layout import layout
    from pixel_render import PixelSim
    from task import COMMANDS, GOALS

    path = Path("checkpoints/neural/policy.pt")
    if not path.exists():
        pytest.skip("Download the neural weights first")
    torch.set_num_threads(1)
    m = load(path)
    s = PixelSim()
    try:
        layout(s, 916531, 0, "яблоко")
        f = s.frames()
        q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)[None]
        top, wrist = [torch.from_numpy(f[c]) for c in ("top", "wrist")]
        with torch.inference_mode():
            for name, cmd in COMMANDS.items():
                text = text_input(cmd)
                event, g, u, state = m(text, top, wrist, q, initial())
                assert EVENTS[event.item()] == "start"
                c, face, yaw, cell = [
                    int(v.argmax()) for v in g.split([4, 6, 4, 8], -1)
                ]
                assert tuple(GOALS[name][c]) == (c, face, yaw)
                assert cell == c or 4 <= cell < 8
                assert u.shape == (1, 6) and u.isfinite().all()
                event, ng, _, _ = m(text, top, wrist, q, state)
                assert EVENTS[event.item()] == "continue"
                torch.testing.assert_close(ng, g)
            text = text_input(COMMANDS["яблоко"])
            seen = []
            state = initial()
            for i in range(341):
                f = s.frames()
                top, hand = [torch.from_numpy(f[c]) for c in ("top", "wrist")]
                q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)[None]
                _, _, u, new = m(text, top, hand, q, state)
                if i in (120, 270, 340):
                    alt = m(text, top, wrist, q, state)[2]
                    seen.append(float((u - alt).abs().max()))
                state = new
                s.step(
                    np.clip(u[0].numpy(), *s.model.actuator_ctrlrange.T), render=False
                )
            assert seen[0] > 0.005 and min(seen[1:]) > 0.1
    finally:
        s.close()


def test_counter_survives_continue():
    torch = pytest.importorskip("torch")
    from brain_act.neural import hard, load

    path = Path("checkpoints/neural/policy.pt")
    if not path.exists():
        pytest.skip("Download the neural weights first")
    with torch.inference_mode():
        brain = load(path).brain
        r = torch.zeros(1, 3)
        for event, after in [
            (4, 0),
            (0, 0),
            (2, 1),
            (0, 1),
            (2, 2),
            (0, 2),
            (3, 0),
            (1, 0),
        ]:
            x = torch.cat([torch.eye(5)[event : event + 1], r], dim=1)
            r = hard(brain.attempt(x))
            assert r.argmax().item() == after


def test_grasp_history_changes_on_retry_and_is_local_to_target():
    torch = pytest.importorskip("torch")
    from brain_act.neural import load

    path = Path("checkpoints/neural/policy.pt")
    if not path.exists():
        pytest.skip("Download the neural weights first")
    with torch.inference_mode():
        m = load(path).act.strategy
        mode = torch.eye(3)[1:2]
        latent = torch.tensor([[0.1, 0.3, 0.25625]])
        codes = torch.eye(160)[100:101]
        token = torch.zeros(1, 64)
        first = torch.eye(4)[:1]
        second = torch.eye(4)[1:2]
        extras = (mode, latent, codes, torch.eye(24)[:1], first)
        y, h = m(first, token, torch.zeros(1, 6), *extras)
        retained, h = m(first, torch.eye(64)[1:2], h, *extras)
        torch.testing.assert_close(retained, y)
        retry, h = m(first, token, h, *extras)
        assert not torch.equal(retry, y)
        other, _ = m(second, token, h, *extras)
        torch.testing.assert_close(other, y)


def test_physics_only_and_replayed_call_list():
    torch = pytest.importorskip("torch")
    from brain_act.neural import Controller, initial, text_input
    from neural_trial import control_tick
    from sim import Sim
    from task import COMMANDS
    from verify_neural import traced_tick

    torch.set_num_threads(1)
    net = Controller().eval()
    s = Sim(render=False)
    reference = Sim(render=False)
    try:
        s.reset("scatter_0")
        reference.reset("scatter_0")
        s.frames = lambda keys: {key: np.zeros((240, 320, 3), np.uint8) for key in keys}
        cmd = text_input(COMMANDS["яблоко"])
        with torch.inference_mode():
            # Force an active event only in this test of the simulation adapter.
            net.brain.emit[-1].weight.zero_()
            net.brain.emit[-1].bias.zero_()
            net.brain.emit[-1].bias[4] = 1.0
            (_, result), calls = traced_tick(
                control_tick, s, net, cmd, initial(), s.model.actuator_ctrlrange.T
            )
        assert "sim.Sim.step" in calls and "sim.Sim.advance" in calls
        assert "brain_act.neural.ActionDecoder.forward" in calls
        assert "sim.Sim._is_success" not in calls
        assert "numpy.clip" in calls
        reference.step(result[-1], render=False)
        np.testing.assert_array_equal(s.data.qpos, reference.data.qpos)
        np.testing.assert_array_equal(s.data.qvel, reference.data.qvel)
    finally:
        reference.close()
        s.close()
