"""Contract of the independent continuous-placement benchmark."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from evaluate import distribution_spec, schedule
from free_layout import positions
from task import layout

torch = pytest.importorskip("torch")


def test_independent_continuous_positions():
    a, b = np.random.default_rng(20279), np.random.default_rng(20279)
    pts = np.stack([positions(a) for _ in range(160)])
    np.testing.assert_array_equal(pts, np.stack([positions(b) for _ in range(160)]))
    assert len(np.unique(pts.reshape(-1, 2), axis=0)) == 640
    d = np.linalg.norm(pts[:, None] - pts[:, :, None], axis=-1) + np.eye(4)
    assert d.min() >= 0.073
    radius = np.linalg.norm(pts - [0.0388353, 0], axis=2)
    assert 0.096 <= radius.min() < 0.098 and 0.278 < radius.max() <= 0.280
    assert (pts[:, :, 1].min(0) < -0.10).all() and (pts[:, :, 1].max(0) > 0.10).all()


def test_distribution_contract():
    assert distribution_spec("scatter") == (layout, {})
    fn, metadata = distribution_spec("free-v1")
    assert fn != layout and metadata["distribution"] == "free-v1"
    assert len(metadata["layout_sha256"]) == 64
    with pytest.raises(ValueError):
        distribution_spec("invalid")


def test_no_teacher():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import brain_act.free_vla
for k in ('mujoco','sim','expert','training','task','free_layout','evaluate','brain_act.policy','brain_act.chunks'):
    assert k not in sys.modules,k
""",
        ],
        check=True,
    )


@pytest.fixture(scope="module")
def free_actor():
    from brain_act.free_vla import load

    ckpt = Path("checkpoints/VLA3R.pt")
    if not ckpt.is_file():
        pytest.skip("Fetch VLA3R.pt first")
    return load(ckpt)


@torch.inference_mode()
def test_no_fixed_pick_slots(free_actor):
    assert not hasattr(free_actor.eyes, "anchors")
    assert not hasattr(free_actor.eyes, "cluster")
    reach = free_actor.reach
    scale = free_actor.eyes.scale.numpy()
    for r in (0.11, 0.18, 0.25):
        first = None
        for offset in (0.0, 0.0008):
            pix = reach.camera.numpy() + scale * (
                reach.origin.numpy() + [r + offset, 0]
            )
            m, v = reach(pix, 0.23, scale)
            u = free_actor.pick.predict([m], v)
            assert u.shape == (145, 6) and np.isfinite(u).all()
            if first is not None:
                assert np.max(np.abs(first - u)) > 1.0e-4
            first = u


@torch.inference_mode()
def test_live_relocalization(free_actor):
    from brain_act.free_vision import detect
    from free_layout import layout
    from sim import CUBES, Sim

    s = Sim(light_render=True)
    seed, _ = schedule(True)
    try:
        for i in [0, 1]:
            layout(s, seed, i, "груша")
            poses, ids = detect(
                free_actor.segment, free_actor.eyes, s.frames(["top"])["top"]
            )
            assert sorted((ids // 24).tolist()) == list(range(4))
            for (p, _), label in zip(poses, ids.tolist(), strict=True):
                truth = s.data.body(CUBES[label // 24]).xpos[:2]
                xy = (
                    p - free_actor.reach.camera.numpy()
                ) / free_actor.eyes.scale.numpy()
                assert np.linalg.norm(xy - truth) < 0.001
    finally:
        s.close()
