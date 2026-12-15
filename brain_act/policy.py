"""Sensor-only actor. Networks select the target, skill, mode and memory at chunk boundaries."""

import numpy as np

from .chunks import decode, release, turn
from .vision import observe, patch, wrist_features


def onehot(n, i):
    return np.eye(n, dtype="f")[i]


def classify(w, head, features):
    a, b, c, d = (w[head + str(i)] for i in range(4))
    return int(np.argmax(c @ np.maximum(0, a @ features + b) + d))


def occupancy(image, w):
    scale, bias = w["projection"]
    table = image[8, 600].astype("f")
    crops = np.stack(
        [patch(image, p, 0.0)[4:-4, 4:-4] for p in w["cells"] * scale + bias]
    )
    return np.mean(np.abs(crops - table).max(-1) > 14, axis=(1, 2))


class Actor:
    def __init__(self, w):
        self.w = w
        self.reset()

    def reset(self):
        self.slots = None
        self.last = 9
        self.cell = self.region = self.state = None
        self.decision = None

    def __call__(self, obs):
        w = self.w
        q = obs.joints
        decision = classify(w, "gate", np.r_[q, occupancy(obs.top, w)])
        self.decision = decision
        if decision == 6:
            return None
        if decision == 5:
            self.slots = None
            return np.einsum("i,itj->tj", np.r_[1, q[:5]], w["recover"])
        if decision < 4:
            if self.slots is None:
                self.slots = observe(obs.top, w)
            self.cell = decision
            m, xy, yaw, _, face, quadrant = self.slots[decision]
            self.region = m
            lang = w["commands"].tolist().index(obs.command)
            features = np.r_[
                onehot(6, lang),
                onehot(6, face),
                onehot(4, quadrant),
                onehot(2, -w["heads"][m]),
            ]
            self.state = classify(w, "intent", features)
            self.last = 9
            return decode(
                w["pick"][m], np.r_[(xy - w["centers"][m]) / 0.0085, yaw / 0.145]
            )
        feedback = 3 if self.last == 9 else self.last + 1
        mode = classify(
            w,
            "motor",
            np.r_[onehot(4, self.cell), onehot(24, self.state), onehot(4, feedback)],
        )
        self.decision = (decision, mode)
        if mode < 3:
            action = turn(w, self.region, self.last, q[4], mode - 1)
            self.state = classify(
                w, "memory", np.r_[onehot(24, self.state), onehot(3, mode)]
            )
            self.last = mode - 1
            return action
        prior = w["priors"][self.last + 17]
        pose = wrist_features(obs.wrist, prior, w["wrist_projection"])
        return release(w, self.cell, self.last, pose, mode - 4)


def load(checkpoint):
    with np.load(checkpoint, allow_pickle=False) as archive:
        return Actor(dict(archive))
