"""The brain chooses every transition. Only measured inputs cross this boundary."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np


class Skill(StrEnum):
    PICK = "pick"
    TURN = "turn_90"
    PLACE = "place"


@dataclass(frozen=True)
class Observation:
    command: str
    top: np.ndarray
    wrist: np.ndarray
    joints: np.ndarray

    def __post_init__(self):
        if not self.command.strip():
            raise ValueError("Missing instruction")
        for image in (self.top, self.wrist):
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError("Expected RGB uint8 at 640x480")
        if self.joints.shape != (6,) or not np.isfinite(self.joints).all():
            raise ValueError("Expected six finite joint readings")


@dataclass(frozen=True)
class Request:
    skill: Skill
    goal: np.ndarray  # Predicted by the brain, never copied from scene metadata.
    restart: bool = False


@dataclass(frozen=True)
class Prediction:
    actions: np.ndarray  # Absolute joint targets, radians, shape (time, 6).
    feedback: np.ndarray  # Learned skill feedback, e.g. completion and error logits.


class Brain(Protocol):
    def reset(self) -> None: ...
    def decide(self, obs: Observation, feedback: np.ndarray | None) -> Request | None: ...


class Motor(Protocol):
    def reset(self) -> None: ...
    def predict(self, obs: Observation, goal: np.ndarray) -> Prediction: ...


class Router:
    """One instance per world. A decision of None means the brain requested STOP."""

    def __init__(self, brain: Brain, motors: dict[Skill, Motor], stride: int = 10):
        if stride <= 0 or not motors:
            raise ValueError("Invalid motor configuration")
        self.brain, self.motors, self.stride = brain, motors, stride
        self.reset()

    def reset(self) -> None:
        self.brain.reset()
        for motor in self.motors.values():
            motor.reset()
        self.active = None
        self.feedback = None
        self.stopped = False

    def __call__(self, obs: Observation) -> np.ndarray | None:
        if self.stopped:
            raise RuntimeError("Reset before the next episode")
        request = self.brain.decide(obs, self.feedback)
        if request is None:
            self.stopped = True
            return None
        if request.skill not in self.motors or not np.isfinite(request.goal).all():
            raise ValueError("Invalid brain output")
        motor = self.motors[request.skill]
        if request.restart or (self.active is not None and request.skill != self.active):
            motor.reset()
        self.active = request.skill
        pred = motor.predict(obs, request.goal)
        a = np.asarray(pred.actions, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 6 or len(a) < self.stride or not np.isfinite(a).all():
            raise ValueError("Expected a complete block of finite joint commands")
        if not np.isfinite(pred.feedback).all():
            raise ValueError("Invalid motor feedback")
        self.feedback = pred.feedback.copy()
        return a[: self.stride].copy()
