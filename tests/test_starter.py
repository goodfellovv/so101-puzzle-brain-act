from dataclasses import fields
from types import SimpleNamespace
import json

import numpy as np
import pytest

from brain_act.router import Observation, Prediction, Request, Router, Skill
from evaluate import SETTLE_TICKS, run_trial, schedule
from generate import motor_labels
from sim import Sim
from task import COMMANDS, Goal, layout


def sensors():
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    return Observation(COMMANDS["груша"], rgb, rgb.copy(), np.zeros(6))


class Decisions:
    def __init__(self, *choices):
        self.choices = choices

    def reset(self):
        self.plan = iter(self.choices)
        self.received = []

    def decide(self, obs, feedback):
        self.received.append(feedback)
        return next(self.plan)


class Motor:
    def __init__(self, value):
        self.value = value
        self.resets = 0

    def reset(self):
        self.resets += 1

    def predict(self, obs, goal):
        return Prediction(np.full((20, 6), self.value), goal)


def test_router_obeys_brain_feedback_and_stop():
    obs = sensors()
    goal = np.array([4.0])
    brain = Decisions(
        Request(Skill.PLACE, goal), Request(Skill.PLACE, goal, True), Request(Skill.PICK, goal), None
    )
    a, b = Motor(0.25), Motor(0.5)
    router = Router(brain, {Skill.PLACE: a, Skill.PICK: b})
    np.testing.assert_array_equal(router(obs), np.full((10, 6), 0.25))
    router(obs)
    assert a.resets == 2
    assert (router(obs) == 0.5).all()
    assert router(obs) is None
    assert brain.received[0] is None
    np.testing.assert_array_equal(brain.received[1], goal)
    with pytest.raises(RuntimeError):
        router(obs)
    router.reset()
    assert router.feedback is None and router.active is None


def test_invalid_command():
    b = Decisions(Request(Skill.PICK, np.zeros(2)))
    with pytest.raises(ValueError):
        Router(b, {Skill.PICK: Motor(np.nan)})(sensors())


def test_independent_schedules():
    assert schedule(True) == schedule(True)
    assert 2**62 <= schedule(True)[0] < 2**63
    seed, fruits = schedule()
    assert seed >= 2**127 and len(fruits) == 10 and set(fruits) == set(COMMANDS)
    assert schedule()[0] != seed


@pytest.mark.parametrize("turns", [0, 1, 2])
def test_labels_cover_teacher_actions(turns):
    e = SimpleNamespace(
        goal=Goal(1, 2, 0.0, 0),
        turns=[{"face": i} for i in range(turns)],
        staging_steps=[2, 5, 9][: turns + 1],
        commands=list(range(13)),
    )
    labels = motor_labels(e, offset=4)
    assert [r["skill"] for r in labels] == ["pick"] + ["turn_90"] * turns + ["place"]
    assert [t for r in labels for t in range(r["start"], r["stop"])] == list(range(4, 17))
    assert json.loads(json.dumps(labels)) == labels


def test_real_scene_observation_and_settling(tmp_path):
    class SensorTest:
        def reset(self):
            self.seen = 0

        def __call__(self, obs):
            assert [f.name for f in fields(obs)] == ["command", "top", "wrist", "joints"]
            assert obs.command == COMMANDS["груша"]
            self.seen += 1
            if self.seen == 2:
                return None
            return obs.joints[None, :]

    sim = Sim()
    try:
        layout(sim, 2**62 + 541, 0, "груша")
        path = tmp_path / "test.npz"
        report = run_trial(sim, SensorTest(), "груша", path, ticks=3)
        assert not report["success"] and report["stopped"] and report["steps"] == 1
        with np.load(path, allow_pickle=False) as data:
            assert len(data["qpos"]) == 2 + SETTLE_TICKS
    finally:
        sim.close()
