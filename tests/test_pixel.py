"""The pixel protocol forbids cached actions and any external pose extractor."""

import ast
import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from evaluate import distribution_spec
from pixel_layout import sample
from transfer_layout import disjoint


def test_new_distribution():
    cases = [sample(761982, j) for j in range(120)]
    assert all(disjoint(x, a) for x, _, a in cases)
    p, f, a = map(np.stack, zip(*cases))
    assert np.all(
        np.abs(p[:, :, 1] - 0.0018) + 0.02 * (abs(np.cos(a)) + abs(np.sin(a))) <= 0.155
    )
    assert np.any(np.linalg.norm(p - [0.24, 0], axis=2) < 0.028)
    assert p[:, :, 0].min() < 0.065 and p[:, :, 0].max() > 0.30
    assert all(len(set(col)) == 6 for col in f.T)
    assert np.all(np.histogram(a, bins=24, range=(-np.pi, np.pi))[0] > 0)
    _, spec = distribution_spec("pixel-v1")
    assert spec["required"] == 7 and spec["wrist_hz"] == 30
    assert "required" not in distribution_spec("tabletop-v1")[1]


def test_actor_api():
    pytest.importorskip("torch")
    import brain_act.pixel as p
    import brain_act.pixel_order as priority

    code = ast.parse(inspect.getsource(p) + "\n" + inspect.getsource(priority))
    imports = {
        i.name for n in ast.walk(code) if isinstance(n, ast.Import) for i in n.names
    }
    imports.update(n.module for n in ast.walk(code) if isinstance(n, ast.ImportFrom))
    assert imports <= {
        "dataclasses",
        "torch",
        "torch.nn",
        "brain_act.pixel",
        "brain_act.pixel_order",
    }
    assert list(inspect.signature(p.PixelACT.forward).parameters) == [
        "self",
        "wrist",
        "joints",
        "goal",
    ]
    assert list(inspect.signature(p.PixelBrain.forward).parameters) == [
        "self",
        "command",
        "top",
    ]
    target = p.Target(1, 3, 0, 1)
    with pytest.raises(FrozenInstanceError):
        target.face = 2


def test_reject_skipping_one_tick(tmp_path):
    torch = pytest.importorskip("torch")
    from brain_act.pixel import Target, tensor
    from pixel_trial import run_trial
    from sim import Sim

    class Motor(torch.nn.Module):
        token = age = 0

        def forward(self, frame, q, goal):
            return q[None]

    class Bad:
        act = Motor()
        goal = Target(0, 0, 0, 0)
        brain = type("B", (), {"progress": 0.0, "success": 0.0})()
        decisions = ((0, "start", (0, 0, 0, 0)),)

        def reset(self):
            self.cache = None

        def step(self, command, top, wrist, q, tick):
            if self.cache is None:
                self.cache = self.act(
                    tensor(wrist), torch.tensor(q).float(), self.goal
                )[0].numpy()
            return self.cache

    env = Sim(render=False)
    try:
        env.reset("scatter_0")
        env.frames = lambda keys: {k: np.zeros((240, 320, 3), np.uint8) for k in keys}
        with pytest.raises(ValueError, match="Invalid network"):
            run_trial(env, Bad(), "груша", tmp_path / "test.npz", 2)
    finally:
        env.close()


@pytest.mark.parametrize("version", ["v2", "v7"])
def test_act_responds_to_rgb_even_between_observation_poses(version):
    torch = pytest.importorskip("torch")
    from brain_act.pixel import Target, load

    weights = Path(f"checkpoints/pixel-{version}.pt")
    if not weights.exists():
        pytest.skip("Optional pixel checkpoint")
    net = load(weights).act
    with torch.inference_mode():
        q = torch.tensor([1.3, -1.0, 1.0, 0.4, 0.0, 0.0])
        target = Target(2, 0, 0, 2)
        rgb = torch.zeros(1, 3, 240, 320)
        u = net(rgb, q, target)
        net.reset()
        v = net(1 - rgb, q, target)
        assert not torch.equal(u, v)
        assert u.shape == v.shape == (1, 6)
