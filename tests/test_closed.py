"""Contract tests for the active two-network control path."""

import ast
import inspect
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from brain_act import closed
from brain_act.floating import load
from brain_act.neural import EVENTS, text_input
from evaluate import apply_conditions, lighting_plan
from neural_trial import control_tick
from pixel_layout import layout
from pixel_render import PixelSim
from task import COMMANDS
from verify_neural import traced_tick


@pytest.fixture(
    scope="module",
    params=["focus", "combined", "reliable", "compare", "recurrent", "visual"],
)
def network(request):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    weights = Path("checkpoints/closed") / (request.param + ".pt")
    if not weights.exists():
        loader = "visual_fetch" if request.param == "visual" else "closed_fetch"
        pytest.skip(f"Install weights with python -m training.{loader}")
    return load(weights)


def test_interface_and_no_external_phase_logic():
    module = ast.parse(inspect.getsource(closed))
    for node in ast.walk(module):
        if isinstance(node, ast.Import):
            assert [x.name for x in node.names] == ["torch"]
        if isinstance(node, ast.ImportFrom):
            assert node.module in {
                "torch",
                "torch.nn",
                "brain_act.neural",
                "brain_act.adapted",
                "brain_act.floating",
                "brain_act.autonomous",
            }
    for kind in (
        closed.ClosedController,
        closed.RecurrentAttention,
        closed.AssemblyBrain,
        closed.ComparisonBrain,
        closed.VisualBrain,
        closed.Opportunity,
        closed.Outcome,
        closed.WatchingBrain,
        closed.ActivityMemory,
        closed.PairedRest,
        closed.EventReadout,
        closed.MissedGrasp,
        closed.SceneValue,
        closed.SceneMemory,
        closed.SensorACT,
        closed.Camera,
        closed.ChunkReadout,
    ):
        code = ast.parse(textwrap.dedent(inspect.getsource(kind)))
        for method in code.body[0].body:
            if not isinstance(method, ast.FunctionDef) or method.name == "__init__":
                continue
            assert not any(
                isinstance(
                    n,
                    (
                        ast.If,
                        ast.IfExp,
                        ast.While,
                        ast.Mod,
                        ast.Pow,
                        ast.Match,
                        ast.For,
                    ),
                )
                for n in ast.walk(method)
            )
            forbidden = {
                "item",
                "numpy",
                "tolist",
                "sin",
                "cos",
                "sqrt",
                "tan",
                "atan2",
                "schedule",
                "step",
                "qpos",
                "sim",
                "age",
                "time",
                "clock",
                "seed",
                "phase",
            }
            assert not any(
                isinstance(n, ast.Attribute) and n.attr in forbidden
                for n in ast.walk(method)
            )
            assert not any(
                isinstance(n, ast.Name) and n.id in forbidden for n in ast.walk(method)
            )
    assert list(inspect.signature(closed.SensorACT.forward).parameters) == [
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    ]
    assert list(inspect.signature(closed.AssemblyBrain.forward).parameters) == [
        "self",
        "command",
        "top",
        "memory",
    ]


@torch.inference_mode()
def test_no_legacy_buffers_and_sensor_dependency(network):
    actuator = network.act
    assert isinstance(actuator.servo, closed.RecurrentAttention)
    assert actuator.initial()[1].shape == (1, 48)
    assert not any(
        hasattr(actuator.servo, n) for n in ["next", "tags", "start", "clock", "time"]
    )
    q = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.30]])
    s = actuator.servo
    h = s.select(torch.zeros(1, 48), torch.ones(1, 1), torch.eye(10)[[0]])[0]
    a = s(h, q, q, q)[0]
    b = s(h, q + 0.24, q, q)[0]
    assert (a - b).abs().amax() > 0.1


@torch.inference_mode()
def test_actual_io_and_rgb_causality(network):
    s = PixelSim()
    seed = 705884
    seen = []
    layers = [network.brain, network.act.wrist, network.act.decoder.joints, network.act]
    handles = [
        layer.register_forward_hook(lambda m, x, y: seen.append((m, x, y)))
        for layer in layers
    ]
    try:
        layout(s, seed, 0, "яблоко")
        plan = {"distribution": "floating-v1", **lighting_plan("floating-v1", seed, 1)}
        apply_conditions(s, plan, 0)
        cmd = text_input(COMMANDS["яблоко"])
        state = network.initial()
        bounds = s.model.actuator_ctrlrange[s._actuators].T
        for tick in range(70):
            seen.clear()
            last = state
            if tick == 0 and isinstance(network.brain, closed.VisualBrain):
                (state, record), calls = traced_tick(
                    control_tick, s, network, cmd, state, bounds
                )
                assert calls.count("brain_act.closed.VisualBrain.forward") == 1
                assert calls.count("brain_act.closed.SensorACT.forward") == 1
            else:
                state, record = control_tick(s, network, cmd, state, bounds)
            top, wrist, q, event, goal, raw, sent = record
            if tick == 0:
                first = wrist
                expected = goal
            assert [v[0] for v in seen] == layers
            assert torch.equal(seen[0][1][1], top.permute(2, 0, 1)[None].float() / 255)
            assert torch.equal(
                seen[3][1][0], wrist.permute(2, 0, 1)[None].float() / 255
            )
            assert torch.equal(seen[3][1][1], q)
            assert seen[3][1][2] is seen[0][2][1]
            assert raw is seen[2][2] is seen[3][2][0]
            assert EVENTS[event.item()] == ("start" if not tick else "continue")
            assert torch.equal(expected, goal)
            np.testing.assert_array_equal(
                sent, raw[0].numpy().astype(float).clip(*bounds)
            )
            np.testing.assert_array_equal(s.data.ctrl[s._actuators], sent)
            if int(state[1][0].argmax()) == 1:
                swap = network(cmd, top, first, q, last)
                assert torch.equal(goal, swap[1])
                assert (raw - swap[2]).abs().max() > 1.0e-5
                assert (state[1][4] - swap[3][1][4]).abs().max() > 0.1
                if isinstance(network.brain, closed.WatchingBrain):
                    # Preserve the last image, never feed actuator readings to
                    # the brain. One interruption should be acknowledged once.
                    memory = state[0]
                    fixed = top.permute(2, 0, 1)[None].float() / 255
                    interruptions = []
                    for j in range(65):
                        decision, current, memory, _ = network.brain(cmd, fixed, memory)
                        assert torch.equal(current, goal)
                        if EVENTS[decision.item()] != "continue":
                            interruptions.append((j, EVENTS[decision.item()]))
                    assert len(interruptions) == 1
                    assert interruptions[0][0] >= 15 and interruptions[0][1] == "retry"
                break
        else:
            pytest.fail("No wrist read from the learned goal-conditioned attention")
    finally:
        s.close()
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def test_skip_requires_another_cube(network):
    if isinstance(network.brain, closed.VisualBrain):
        assert not hasattr(network.brain, "event")
        assert not hasattr(network.brain, "history")
        assert not hasattr(network.brain, "judge")
        actions = torch.eye(6)
        old = torch.eye(4)[[0]].expand(6, -1)
        events = network.brain.audit(actions, old).tolist()
        assert [EVENTS[i] for i in events] == [
            "continue",
            "retry",
            "advance",
            "advance",
            "advance",
            "stop",
        ]
    elif isinstance(network.brain, closed.ComparisonBrain):
        names = [EVENTS.index("skip"), EVENTS.index("skip")]
        x = torch.eye(6)[names]
        old = torch.eye(4)[[0, 1]]
        dst = torch.eye(4)[[0, 2]]
        out = network.brain.event(x, old, dst)
        assert [EVENTS[k] for k in out.argmax(1)] == ["retry", "skip"]
