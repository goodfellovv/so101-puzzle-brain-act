"""Hierarchical policy. Inputs are RGB, text and six joint readings only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .hand import HandEncoder, hand_pixels
from .language import Language
from .progress import changes, progress_net, snapshot, windows
from .reasoning import Reasoning
from .scene_encoder import Eyes, small_dino
from .skill_act import SkillACT
from .vision import fit, patch


class VLA(nn.Module):
    def __init__(self, config, tokenizer):
        super().__init__()
        self.language = Language(config, tokenizer)
        self.eyes = Eyes(small_dino())
        self.orientation = HandEncoder()
        self.progress = progress_net()
        self.reason = Reasoning()
        self.gate = nn.Sequential(nn.Linear(10, 64), nn.GELU(), nn.Linear(64, 7))
        self.match = nn.Sequential(nn.Linear(8, 48), nn.GELU(), nn.Linear(48, 2))
        self.pick, self.turn, self.place = [SkillACT(i).double() for i in range(3)]
        self.reset()

    def reset(self):
        self.text = self.intent = self.scene = self.filled = None
        self.cell = self.region = self.previous = None
        self.pending = []
        self.last_frame = self.sent = None
        self.decision = self.board_view = self.view = None

    def choose(self, obs):
        q = obs.joints
        filled = self.eyes.occupied(self.eyes.cells(obs.top)).argmax(1)
        features = torch.cat([torch.as_tensor(q, dtype=torch.float32), filled.float()])
        phase = int(self.gate(features).argmax())
        if phase == 5:
            self.decision = ("recover",)
            return self.pick.predict([16], q[:5])[:52]
        if phase == 4:
            self.view = self.orientation(hand_pixels(obs.wrist)[None]).argmax(1)
            mode = self.reason.holding(
                self.intent[0], self.view, self.cell, self.previous, self.filled
            )
            if mode < 3:
                history = self.region if self.previous == 3 else self.previous + 16
                self.previous = mode
                self.decision = ("turn", history, mode)
                return self.turn.predict([history, mode], [q[4]])
            self.decision = ("place", self.cell, self.previous, mode - 3)
            offset = self.eyes.wrist(self.eyes.hand(obs.wrist, self.previous))
            return self.place.predict(self.decision[1:], offset.numpy())
        crops = [patch(obs.top, p, 0.0) for p in self.eyes.targets.numpy()]
        ids = self.eyes.appearance(self.eyes.visual(crops)).argmax(1)
        self.board_view = (filled.tolist(), ids.tolist())
        request = self.reason.at_table(self.intent, filled, ids)
        if request >= 4:
            self.decision = ("stop" if request == 4 else "reject",)
            return None
        self.filled = filled
        self.cell = request
        return self.pick_from_scene(obs, request)

    def pick_from_scene(self, obs, request):
        if self.scene is None:
            group, _, objects = self.eyes.locate(obs.top)
            self.scene = group, objects
        group, objects = self.scene
        tokens = torch.stack([objects // 24, torch.full_like(objects, request)], 1)
        scores = self.match(F.one_hot(tokens, 4).flatten(1).float()).softmax(1)
        self.region = group * 4 + int(scores[:, 1].argmax())
        self.previous = 3
        self.decision = ("pick", self.region, request)
        # Re-register the live target instead of reusing its initial pose.
        anchor = self.eyes.anchors[self.region].numpy()
        scale = self.eyes.scale.numpy()
        p, a = fit(obs.top, anchor, scale[0] * 0.02)
        goal = np.r_[(p - anchor) / (scale * 0.0085), a / 0.145, 0.0, 0.0]
        return self.pick.predict([self.region], goal)

    @torch.inference_mode()
    def forward(self, obs):
        if self.text is None:
            self.text = obs.command
            self.intent = self.language(self.text)
        if self.text != obs.command:
            raise ValueError("One fixed command per episode")
        current = snapshot(obs)
        if self.sent is not None:
            x = changes(self.last_frame, current, self.sent[-1])
            if int(self.progress(x).argmax()) == 1:
                self.decision = ("repeat",)
                self.last_frame = current
                return self.sent.copy()
        if not self.pending:
            output = self.choose(obs)
            if output is None:
                self.sent = None
                return None
            self.pending = windows(output)
        else:
            self.decision = ("continue",)
        self.sent = self.pending.pop(0)
        self.last_frame = current
        return self.sent.copy()


def load(checkpoint):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    actor = VLA(bundle["config"], bundle["tokenizer"])
    actor.load_state_dict(bundle["model"], assign=True)
    return actor.eval()
