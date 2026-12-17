"""Experimental RGB-only registration before choosing the first pickup."""

import torch
from torch import nn

from .clearance import Clearance, priorities
from .free_vision import detect
from .free_vla import FreeVLA
from .mount import balance, correct, features, rectify
from .router import Observation

ENTRY_TICKS = 32


class Entry(nn.Module):
    """Learned choice to approach the observation pose and continuous motion head."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(6, dtype=torch.float64))
        self.select = nn.Linear(6, 2).double()
        self.motion = nn.Linear(6, ENTRY_TICKS * 6).double()
        self.mount = nn.Linear(338, 3).double()

    def move(self, q):
        x = torch.as_tensor(q, dtype=torch.float64)
        if int(self.select((x - self.center).abs()).argmax()):
            return self.motion(x).reshape(-1, 6).numpy()
        return None


class TransferVLA(FreeVLA):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.entry = Entry()
        self.segment.split_contacts = False
        self.clearance = None

    def reset(self):
        super().reset()
        self.offset = self.gain = self.top_view = None
        self.initial_command = None

    def choose(self, obs):
        if self.clearance is not None and self.cell is None and int(self.intent[0]) < 6:
            poses, objects = detect(self.segment, self.eyes, obs.top)
            if poses:
                scale = self.eyes.scale.numpy()
                selection = self.clearance.request(
                    poses, scale, self.reach, objects, self.intent
                )
                if selection is not None:
                    src, destination = selection
                    p, a = poses[src]
                    region, x = self.reach(p, a, scale)
                    if destination is None:
                        # The first pickup uses the same ACT as the regular board policy.
                        self.region = region
                        self.cell = int(objects[src]) // 24
                        self.filled = torch.zeros(4, dtype=torch.long)
                        self.previous = 3
                        self.decision = ("pick", region, self.cell, self.cell)
                        return self.pick.predict([region], x)
                    self.decision = ("clear", int(objects[src]) // 24, destination)
                    return self.clearance.predict(self.pick, region, x, destination)
        output = super().choose(obs)
        if self.decision[0] == "place" and hasattr(self.place, "phase"):
            q = torch.as_tensor(obs.joints, dtype=torch.float64)
            if int(self.place.phase(q).argmax()) == 0:
                self.decision = ("approach", *self.decision[1:])
                return output[:28]
            return output[28:]
        return output

    @torch.inference_mode()
    def forward(self, obs):
        if self.initial_command is None:
            self.initial_command = obs.command
        if obs.command != self.initial_command:
            raise ValueError("One fixed command per episode")
        if self.offset is None:
            u = self.entry.move(obs.joints)
            if u is not None:
                self.decision = ("align",)
                return u
            self.gain = balance(obs.top)
            rgb = correct(obs.top, self.gain)
            x = torch.as_tensor(features(rgb), dtype=torch.float64)
            self.offset = self.entry.mount(x).numpy()
        self.top_view = rectify(
            correct(obs.top, self.gain),
            self.offset,
            self.eyes.scale.numpy(),
            self.segment.split_contacts,
        )
        view = Observation(
            obs.command, self.top_view, correct(obs.wrist, self.gain), obs.joints
        )
        return super().forward(view)


def load(checkpoint):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    actor = TransferVLA(bundle["config"], bundle["tokenizer"])
    if "clearance.drop.weight" in bundle["model"]:
        actor.clearance = Clearance()
        if "clearance.priority.0.weight" in bundle["model"]:
            actor.clearance.priority = priorities()
    if "turn.duration.weight" in bundle["model"]:
        from .side import SidePlace, SideTurn

        actor.turn = SideTurn().double()
        actor.place = SidePlace().double()
        if "place.phase.weight" in bundle["model"]:
            actor.place.phase = nn.Linear(6, 2).double()
    actor.load_state_dict(bundle["model"], assign=True)
    actor.turn.length = bundle.get("turn_length", actor.turn.length)
    actor.place.length = bundle.get("place_length", actor.place.length)
    actor.segment.split_contacts = bundle.get("split_contacts", False)
    actor.segment.full_edges = bundle.get("full_edges", False)
    return actor.eval()
