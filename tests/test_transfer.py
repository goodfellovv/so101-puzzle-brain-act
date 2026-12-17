"""Contracts for the transfer distribution and the RGB-only policy."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from brain_act.mount import balance, correct, features, rectify, transform
from evaluate import distribution_spec
from sim import CUBES, Sim
from task import top_face
from transfer_layout import NAME, disjoint, layout, sample


def test_separating_axis_uses_the_actual_yaw():
    centers = np.array([[0, 0], [0.045, 0], [0.17, 0], [0.17, 0.08]])
    assert disjoint(centers, np.zeros(4))
    assert not disjoint(centers, np.array([0, np.pi / 4, 0, 0]))


def test_sampling_covers_board_and_close_objects():
    cases = [sample(918048, i) for i in range(120)]
    assert all(disjoint(x, yaw) for x, _, yaw in cases)
    x = np.stack([r[0] for r in cases])
    d = np.linalg.norm(x[:, None] - x[:, :, None], axis=-1) + np.eye(4)
    assert d.min() < 0.055
    assert (np.linalg.norm(x - [0.24, 0], axis=2) < 0.03).any()
    assert all(len(set(col)) == 6 for col in np.stack([r[1] for r in cases]).T)
    fn, metadata = distribution_spec(NAME)
    assert fn is layout and len(metadata["layout_sha256"]) == 64


def test_replayable_setup_includes_camera_and_pose():
    s = Sim(render=False)

    def state(i):
        layout(s, 918048, i, "яблоко")
        faces = sample(918048, i)[1]
        assert [top_face(s.data.body(n)) for n in CUBES] == faces.tolist()
        return [
            s.data.qpos.copy(),
            s.model.cam_pos[0].copy(),
            s.model.cam_quat[0].copy(),
            s.model.light_diffuse.copy(),
        ]

    try:
        a, b, c = state(0), state(1), state(0)
        for initial, other, repeated in zip(a, b, c, strict=True):
            np.testing.assert_array_equal(initial, repeated)
            assert not np.array_equal(initial, other)
    finally:
        s.close()


def test_rectification_directions_and_image_shape():
    scale = [1500.0, -1500.0]
    rgb = np.full((480, 640, 3), [109, 98, 82], dtype=np.uint8)
    np.testing.assert_array_equal(correct(rgb, balance(rgb))[100, 100], [218, 196, 164])
    assert features(rgb).shape == (338,)
    np.testing.assert_array_equal(rectify(rgb, [0, 0, 0], scale), rgb)
    np.testing.assert_allclose(transform([0.010, 0.012, 0], scale)[:, 2], [15.0, -18.0])


def test_no_physics_imported_by_actor():
    pytest.importorskip("torch")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import brain_act.transfer
import brain_act.side
for k in ('mujoco','sim','expert','training','task','transfer_layout','evaluate'):
    assert k not in sys.modules,k
""",
        ],
        check=True,
    )


def test_calibration_precedes_transfer_without_new_commands():
    torch = pytest.importorskip("torch")
    from brain_act.router import Observation
    from brain_act.transfer import load

    ckpt = Path("checkpoints/S07.pt")
    if not ckpt.is_file():
        pytest.skip("S07.pt is required for the physical policy test")
    actor = load(ckpt)
    rgb = np.full((480, 640, 3), 127, dtype=np.uint8)
    q = actor.entry.center.numpy() + [0.15, 0.12, 0.08, 0.04, 0.12, 0.1]
    obs = Observation("Собери грушу.", rgb, rgb, q)
    u = actor(obs)
    assert actor.decision == ("align",)
    assert np.abs(u[0] - q).max() < 0.01
    np.testing.assert_allclose(u[-1], actor.entry.center.numpy(), atol=1e-8)
    with pytest.raises(ValueError):
        actor(Observation("Собери яблоко.", rgb, rgb, q))
    actor.reset()
    assert actor.initial_command is None and actor.offset is None
    with torch.inference_mode():
        scene = np.array([[0.24, 0], [0.14, 0.11], [0.145, -0.113], [0.22, 0.11]])
        assert actor.clearance.select(scene) == (0, 2)
        assert actor.clearance.select(scene[[3, 0, 1, 2]]) == (1, 2)
        assert actor.clearance.select(scene[1:]) is None


def test_split_touching_components_preserves_isolated_detection():
    pytest.importorskip("torch")
    from brain_act.free_vision import rectangles

    m = np.zeros((120, 160), np.uint8)
    m[10:42, 12:44] = 1
    m[40:72, 43:75] = 1
    m[30:62, 95:127] = 1
    isolated = list(rectangles(m, 31.0))
    boxes = list(rectangles(m, 31.0, split_contacts=True))
    assert len(isolated) == 1 and len(boxes) == 3
    assert isolated[0] in boxes


def test_color_and_yaw_change_without_telling_the_policy():
    from transfer_layout import configure

    s = Sim(render=False)
    try:
        s.reset("scatter_0")
        configure(s, 918048, 3)
        changed = s.model.cam_quat[0].copy()
        lighting = s.model.light_diffuse.copy()
        configure(s, 918048, 3)
        np.testing.assert_array_equal(changed, s.model.cam_quat[0])
        np.testing.assert_array_equal(lighting, s.model.light_diffuse)
        assert abs(changed[3]) > 0.003
        assert np.ptp(lighting[0]) > 0
    finally:
        s.close()


def test_offline_audit_counts_contiguous_parking_and_excludes_settling():
    from report_transfer import describe

    actions = np.ones((12, 6))
    actions[1:4] = 0
    actions[7] = 0
    actions[9:12] = 0
    pose = np.zeros((20, 34))
    pose[9:13, 8] = 0.06
    pose[15:, 15] = 0.08
    metrics = describe(actions, pose, np.zeros(6))
    assert metrics["park_end_ticks"] == [4, 12]
    assert metrics["crossings_above_40mm"] == [1, 0, 0, 0]


def test_side_act_lengths_and_preserved_contact_predictions():
    torch = pytest.importorskip("torch")
    from brain_act.side import SidePlace, SideTurn
    from brain_act.skill_act import SkillACT

    def read(path, part, model):
        if not path.is_file():
            pytest.skip(f"Need {path} for the teacher/student test")
        state = torch.load(path, weights_only=True, mmap=True)["model"]
        model.load_state_dict(
            {k[len(part) :]: v for k, v in state.items() if k.startswith(part)},
            assign=True,
        )
        return model.eval()

    base = Path("checkpoints/S11.pt")
    new = Path("checkpoints/S12.pt")
    with torch.inference_mode():
        old = read(base, "turn.", SkillACT(1))
        turn = read(new, "turn.", SideTurn())
        place = read(new, "place.", SidePlace())
        place.length = 150
        for history in [0, 1, 2, 16, 17, 18]:
            for mode in range(3):
                goal = [history, mode]
                q = [float(mode - 1)]
                original = old.predict(goal, q)
                predicted = turn.predict(goal, q)
                if history < 16:
                    assert predicted.shape == (291, 6)
                    np.testing.assert_allclose(
                        predicted[:288], original[:288], atol=1e-8
                    )
                else:
                    assert predicted.shape == (270, 6)
                    np.testing.assert_allclose(
                        predicted[4:267], original[25:288], atol=1e-8
                    )
                approach = place.predict([0, mode, 1], [0.0])
                assert approach.shape == (178, 6)
                np.testing.assert_allclose(approach[:28], original[288:], atol=1e-8)


def test_pauses_keep_both_loaded_transports():
    torch = pytest.importorskip("torch")
    from training.domain_pauses import compact

    teacher = torch.arange(316, dtype=torch.float64).view(1, -1, 1)
    student = compact(teacher)
    assert student.shape == (1, 288, 1)
    torch.testing.assert_close(student[:, :142], teacher[:, :142])
    torch.testing.assert_close(student[:, 142:151], teacher[:, 151:160])
    torch.testing.assert_close(student[:, -80:], teacher[:, -80:])
    assert (torch.diff(student.flatten()) > 0).all()


def test_full_size_contact_split_and_duplicate_suppression():
    from brain_act.separation import extra

    rgb = np.full((480, 640, 3), 170, dtype=np.uint8)
    mask = np.zeros((480, 640), dtype=np.uint8)
    for i, x in enumerate([283, 347]):
        mask[210:272, x - 31 : x + 31] = 1
        rgb[210:272, x - 31 : x + 31] = [230, 15 + i * 70, 90]
    mask[228:254, 314:316] = 1
    rgb[228:254, 314:316] = 30
    found = list(extra(mask, rgb, 31.0, []))
    assert len(found) == 2
    xs = sorted(p[0] for p, _ in found)
    np.testing.assert_allclose(xs, [282.5, 346.5], atol=2.0)
    assert not list(extra(mask, rgb, 31.0, found))
    assert len(list(extra(mask, rgb, 31.0, found[:1]))) == 1
