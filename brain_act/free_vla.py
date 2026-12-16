"""Hierarchical RGB actor with a continuously conditioned pickup policy."""

import torch
from torch.nn import functional as F

from .free_vision import detect, segmenter
from .radial import Reach
from .vla import VLA


class FreeVLA(VLA):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        del self.eyes.cluster, self.eyes.anchors
        self.segment = segmenter()
        self.reach = Reach()

    def pick_from_scene(self, obs, request):
        poses, objects = detect(self.segment, self.eyes, obs.top)
        if not poses:
            self.decision = ("no_detection",)
            return None
        tokens = torch.stack([objects // 24, torch.full_like(objects, request)], 1)
        scores = self.match(F.one_hot(tokens, 4).flatten(1).float()).softmax(1)
        index = int(scores[:, 1].argmax())
        p, a = poses[index]
        self.region, x = self.reach(p, a, self.eyes.scale.numpy())
        self.previous = 3
        self.decision = ("pick", self.region, request, int(objects[index]) // 24)
        return self.pick.predict([self.region], x)


def load(checkpoint):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    actor = FreeVLA(bundle["config"], bundle["tokenizer"])
    actor.load_state_dict(bundle["model"], assign=True)
    actor.turn.length = bundle.get("turn_length", actor.turn.length)
    return actor.eval()
