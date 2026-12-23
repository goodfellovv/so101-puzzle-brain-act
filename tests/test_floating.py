"""Contract, independent scoring, visual site selection and absolute-action checks."""

import ast
import inspect
from pathlib import Path

import mujoco
import numpy as np
import pytest

from evaluate import apply_conditions, distribution_spec, lighting_plan
from floating_scene import coverage, score_at
from sim import CELL_CENTERS, CUBES
from task import COMMANDS, GOALS


def test_tape_is_optical_only():
    from pixel_layout import layout
    from pixel_render import PixelSim

    sim = PixelSim()
    try:
        arrange, meta = distribution_spec("floating-v1")
        assert arrange is layout
        assert meta["required"] == 7 and meta["marker"] is False
        layout(sim, 710353, 0, "яблоко")
        p = sim.data.qpos.copy()
        rgb = sim.frames(["top"])["top"]
        sim.advance(telemetry=False)
        after = sim.data.qpos.copy()
        arrange(sim, 710353, 0, "яблоко")
        apply_conditions(sim, meta, 0)
        np.testing.assert_array_equal(sim.data.qpos, p)
        assert not np.array_equal(rgb, sim.frames(["top"])["top"])
        assert sim.model.material("blue_tape").rgba[3] == 0
        sim.advance(telemetry=False)
        np.testing.assert_array_equal(sim.data.qpos, after)
    finally:
        sim.close()


def test_no_recentering_after_the_drop():
    from pixel_layout import set_cubes
    from sim import Sim

    sim = Sim(render=False, light_render=True)
    try:
        fruit = "банан"
        sim.reset("scatter_0", goal=GOALS[fruit])
        expected = np.array([0.207, 0.072])
        f = GOALS[fruit][0][1]
        set_cubes(sim, expected + np.array(CELL_CENTERS), [f] * 4, [0.0] * 4)
        for key in CUBES:
            sim.data.joint(key + "_free").qpos[2] = 0.01994
        mujoco.mj_forward(sim.model, sim.data)
        assert score_at(sim, fruit, expected)["success"]
        assert not sim._is_success()
        assert not score_at(sim, fruit, expected + [0.003, 0])["success"]
        assert not score_at(sim, "яблоко", expected)["success"]
        sim.data.joint(CUBES[1] + "_free").qpos[0] += 0.004
        mujoco.mj_forward(sim.model, sim.data)
        assert [x["success"] for x in score_at(sim, fruit, expected)["cells"]] == [
            True,
            False,
            True,
            True,
        ]
    finally:
        sim.close()


def test_coverage_counts_completed_only():
    rows = [
        {"site": [0.20, 0.06], "success": True},
        {"site": [0.21, -0.06], "success": True},
        {"site": [0.23, 0.09], "success": False},
    ]
    assert coverage(rows)["unique_sites_mm"] == 2
    np.testing.assert_allclose(coverage(rows)["successful_span_mm"], [10, 120])


def test_floating_model_inputs():
    pytest.importorskip("torch")
    from brain_act import floating

    tree = ast.parse(inspect.getsource(floating))
    # The only format switch runs when reading a checkpoint, before control.
    loader = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load"
    )
    assert [n.module for n in ast.walk(loader) if isinstance(n, ast.ImportFrom)] == [
        "brain_act.closed"
    ]
    assert [ast.unparse(n.test) for n in ast.walk(loader) if isinstance(n, ast.If)] == [
        "'act.servo.progress.weight' in w"
    ]
    variation = next(n for n in ast.walk(loader) if isinstance(n, ast.If))
    assert {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    } == {
        "torch",
        "torch.nn",
        "brain_act.adapted",
        "brain_act.neural",
        "brain_act.closed",
    }
    assert {
        name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for name in node.names
    } == {"torch"}
    assert not any(
        n is not variation
        and isinstance(n, (ast.If, ast.IfExp, ast.While, ast.Mod, ast.Pow, ast.Match))
        for n in ast.walk(tree)
    )
    assert not any(
        isinstance(n, ast.Attribute)
        and n.attr in {"item", "tolist", "numpy", "atan2", "sin", "cos", "sqrt", "pow"}
        for n in ast.walk(tree)
    )
    assert list(inspect.signature(floating.FreeBrain.forward).parameters) == [
        "self",
        "command",
        "top",
        "history",
    ]
    assert list(inspect.signature(floating.FreeACT.forward).parameters) == [
        "self",
        "wrist",
        "q",
        "goal",
        "hidden",
    ]


def test_choice_is_visual_and_held_across_attempts():
    torch = pytest.importorskip("torch")
    from brain_act.floating import load
    from brain_act.neural import text_input
    from pixel_layout import layout
    from pixel_render import PixelSim

    weights = Path("checkpoints/float/policy.pt")
    if not weights.is_file():
        pytest.skip("Install floating weights")
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = load(weights)
    sim = PixelSim()
    plan = {"distribution": "floating-v1", **lighting_plan("floating-v1", 171299, 4)}
    try:
        apply_conditions(sim, plan, 0)
        cmd = text_input(COMMANDS["вишня"])
        sites = []
        with torch.inference_mode():
            for i in range(4):
                layout(sim, 710132, i, "вишня")
                f = sim.frames()
                t, w = map(torch.from_numpy, (f["top"], f["wrist"]))
                q = torch.tensor(sim.data.qpos[:6], dtype=torch.float32)[None]
                _, goal, action, state = m(cmd, t, w, q, m.initial())
                assert tuple(goal.shape) == (1, 24) and tuple(action.shape) == (1, 6)
                sites.append(goal[0, -2:].numpy())
                _, next_goal, _, _ = m(cmd, t.flip(0), w, q, state)
                assert torch.equal(next_goal[:, -2:], goal[:, -2:])
            assert np.ptp(sites, axis=0).max() > 0.03
            # At equal visual evidence, recurrent query, and joint readings, the
            # predicted site must actually influence the final joint layer.
            y = []
            for site in [
                sites[np.argmin(np.array(sites)[:, 1])],
                sites[np.argmax(np.array(sites)[:, 1])],
            ]:
                chunk = m.act.decoder(
                    torch.eye(64)[22:23],
                    torch.eye(18)[4:5],
                    torch.zeros(1, 6),
                    torch.tensor([[-6.0, 6.0, -6.0]]),
                    q,
                    torch.tensor(site)[None],
                )
                y.append(chunk)
            assert (y[0] - y[1]).abs().max() > 0.05
    finally:
        sim.close()
