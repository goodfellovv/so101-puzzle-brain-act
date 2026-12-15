"""Sensor-only inference. Dispatch the predictions of the learned executive."""

import torch
from torch import nn

from .executive import Executive
from .scene_encoder import Eyes, small_dino
from .skill_act import SkillACT


class Hierarchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.eyes = Eyes(small_dino())
        self.brain = Executive()
        self.pick, self.turn, self.place = [SkillACT(i).double() for i in range(3)]
        self.reset()

    def reset(self):
        self.scene = None
        self.hidden = None
        self.cell = self.region = self.previous = None
        self.decision = None

    @torch.inference_mode()
    def forward(self, obs):
        q = obs.joints
        filled = self.eyes.occupied(self.eyes.cells(obs.top)).argmax(1)
        features = torch.cat([torch.as_tensor(q, dtype=torch.float32), filled.float()])
        request = int(self.brain.gate(features).argmax())
        if request == 6:
            self.decision = ("stop",)
            return None
        if request == 5:
            self.reset()
            self.decision = ("recover",)
            return self.pick.predict([16], q[:5])[:52]
        if request < 4:
            if self.scene is None:
                self.scene = self.eyes.locate(obs.top)
            group, poses, objects = self.scene
            self.cell = request
            slot = self.brain.select(objects, self.cell)
            self.region = group * 4 + slot
            self.previous = None
            self.hidden = self.brain.start(
                obs.command, int(objects[slot]), self.region, self.cell
            )
            self.decision = ("pick", self.region, self.cell)
            return self.pick.predict([self.region], poses[slot])
        sequence = self.brain.sequence
        choice = sequence.action(self.hidden).argmax(1)
        mode = int(choice)
        if mode < 3:
            history = self.region if self.previous is None else self.previous + 16
            self.decision = ("turn", history, mode)
            self.hidden = sequence.advance(self.hidden, choice)
            self.previous = mode
            return self.turn.predict([history, mode], [q[4]])
        visual = self.eyes.hand(obs.wrist, self.previous)
        offset = self.eyes.wrist(visual)
        self.decision = ("place", self.cell, self.previous, mode - 3)
        return self.place.predict([self.cell, self.previous, mode - 3], offset.numpy())


def load(checkpoint):
    actor = Hierarchy()
    actor.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True),
        assign=True,
    )
    return actor.eval()
