"""Sensor-driven chunk imitation. No simulator, motion labels, counters or teacher."""

import torch
from torch import nn

from brain_act.adapted import Appearance
from brain_act.neural import Readout, SceneTokens, Wrist


class PoseQueries(nn.Module):
    """Predict a chunk of absolute motor targets conditioned on visual attention."""

    def __init__(self, size):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, size, 48))
        self.context = nn.Parameter(torch.randn(1, 3, 48))
        self.transformer = nn.TransformerDecoderLayer(
            48, 4, 96, dropout=0, batch_first=True
        )
        self.encode = nn.Sequential(nn.Linear(2, 32), nn.Tanh())
        self.project = nn.Linear(48, 3 * 36 * 6)

    def features(self, mode, latent):
        v = torch.cat(
            (torch.ones_like(latent[:, :1]), latent, self.encode(latent[:, ::2])), -1
        )
        return (mode[:, :, None] * v[:, None, :]).flatten(1)

    def keys(self):
        return self.transformer(self.query, self.context)[0]

    def forward(self, mode, latent):
        values = self.features(mode, latent)
        return (values @ self.project(self.keys()).reshape(-1, 108).T).reshape(
            len(mode), -1, 6
        )


class TrackingAttention(nn.Module):
    """Recurrent attention over predicted poses using proprioceptive feedback."""

    def __init__(self, size):
        super().__init__()
        self.embed = nn.Linear(size, 24, bias=False)
        self.finger = nn.Linear(size, 1, bias=False)
        self.observe = nn.Linear(4, 16)
        self.align = nn.Sequential(
            nn.Linear(40, 96), nn.SiLU(), nn.Linear(96, size + 3)
        )

    def forward(self, state, target, q, previous):
        expect = torch.cat((target[:, :5], self.finger(state)), -1)
        error = (q - expect).abs()
        speed = (q - previous).abs()
        signals = torch.cat(
            [
                error[:, :5].amax(1, True),
                error[:, 5:],
                speed[:, :5].amax(1, True),
                speed[:, 5:],
            ],
            -1,
        )
        x = torch.cat((self.embed(state), self.observe(signals).tanh()), -1)
        scores = self.align(x)
        return scores[:, :-3], scores[:, -3:]


class JointAttention(nn.Module):
    """Two attention heads over measured joints, predicted targets and visual recovery."""

    def __init__(self, size):
        super().__init__()
        self.speed = nn.Sequential(nn.Linear(size + 1, 64), nn.SiLU(), nn.Linear(64, 2))
        self.appearance = nn.Linear(3, 2)
        self.recovery = nn.Linear(3, 1)

    def forward(self, state, target, q, visual):
        dist = (q[:, :5] - target[:, :5]).abs().amax(1, True)
        logits = self.speed(torch.cat((state, dist), -1))
        k = logits.sigmoid()
        weights = torch.cat((k[:, :1].expand(-1, 5), k[:, 1:]), -1)
        motor = (
            torch.stack((1 - weights, weights), 1) * torch.stack((q, target), 1)
        ).sum(1)
        rgb = visual.softmax(-1)
        other = torch.cat((q[:, :5], self.recovery(rgb)), -1)
        return (
            self.appearance(rgb).softmax(-1)[:, None] @ torch.stack((motor, other), 1)
        ).squeeze(1)


class GraspACT(nn.Module):
    """An isolated wrist-to-joints skill. The goal identifies the requested part."""

    def __init__(self, size):
        super().__init__()
        self.adapt = Appearance((80, 240, 0, 240), (14, 56, 60, 115))
        self.attention = SceneTokens()
        self.readout = Readout()
        self.wrist = Wrist()
        self.poses = PoseQueries(size)
        self.track = TrackingAttention(size)
        self.motor = JointAttention(size)

    def initial(self, q):
        return (
            q.new_zeros(len(q), self.poses.query.shape[1]),
            q,
            q,
            q.new_zeros(len(q), 2, 3, 240, 320),
            q.new_zeros(len(q), 7),
        )

    def forward(self, wrist, q, goal, hidden):
        state, target, previous, views, optics = hidden
        frame, optics = self.adapt(wrist, optics)
        raw, events = self.track(state, target, q, previous)
        focus = raw.softmax(-1)
        write = events[:, :2].sigmoid()[:, :, None, None, None]
        views = (1 - write) * views + write * frame[:, None]
        att, indices, visual, _ = self.attention(views)
        mode, z, _ = self.readout(att, indices, visual, goal)
        chunk = self.poses(mode, z)
        target = (focus[:, None] @ chunk).squeeze(1)
        evidence = self.wrist(frame[:, :, ::2, ::2])
        action = self.motor(focus, target, q, evidence)
        return action, events[:, 2], (focus, target, q, views, optics)


def load_grasp(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = GraspACT(weights["poses.query"].shape[1])
    model.load_state_dict(weights)
    return model.eval()
