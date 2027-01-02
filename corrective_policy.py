"""Neural wrist-conditioned correction and overhead return detector.

All runtime state lives in the policy. There are no task steps, image
coordinate readouts, calls to a training simulator, or reference poses.
"""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.closed import SensorACT
from brain_act.neural import hard


class ReturnView(nn.Module):
    """Fixed crop already provided by the brain. No explicit pose or coordinates."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(12, 12, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, 1, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(16 * 15 * 6, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

    def forward(self, rgb, ref):
        delta = (rgb - ref) * 4
        features = torch.cat(((rgb - 0.5) * 2, (ref - 0.5) * 2, delta, delta.abs()), 1)
        return self.encode(features)


class SquareEvidence(nn.Module):
    """Attention over local visual matches without a coordinate or angle readout."""

    def __init__(self):
        super().__init__()
        self.window = nn.Linear(2, 4 * 28 * 28 * 2)
        self.token = nn.Sequential(
            nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU()
        )
        self.output = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 2))

    def patches(self, view, site):
        grid = self.window(site).view(-1, 4 * 28, 28, 2)
        glimpse = F.grid_sample(view, grid, align_corners=False)
        return glimpse.unflatten(2, (4, 28)).transpose(1, 2)

    @staticmethod
    def signals(views, reference):
        a, b = views.flatten(0, 1), reference.flatten(0, 1)
        local = F.unfold(a, 16).reshape(len(a), 3, 256, 169)
        ref = b[:, :, 4:-4, 4:-4].reshape(len(a), 3, 256, 1)
        left = local - local.mean(2, keepdim=True)
        right = ref - ref.mean(2, keepdim=True)
        colour = (local.mean(2) - ref.mean(2)).abs()

        def affinity(x, y):
            return F.cosine_similarity(
                x.flatten(1, 2), y.flatten(1, 2), dim=1, eps=0.005
            )

        similarity = affinity(left, right)
        contrast = affinity(local - 0.5, ref - 0.5)
        loss = (local - ref).abs().mean((1, 2))
        return (
            torch.cat([colour, torch.stack([similarity, contrast, loss], 1)], 1)
            .transpose(1, 2)
            .unflatten(0, (-1, 4))
        )

    def decide(self, features, piece):
        tokens = self.token(features).amax(2)
        chosen = (piece[:, None] @ tokens).squeeze(1)
        return self.output(torch.cat([chosen, tokens.mean(1), tokens.amin(1)], 1))

    def forward(self, view, site, reference, piece):
        return self.decide(self.signals(self.patches(view, site), reference), piece)


class MotionQuery(nn.Module):
    """Attention over a joint proposal, recurrently conditioned on sensor feedback."""

    def __init__(self, width=48, size=300, two_scale=False):
        super().__init__()
        self.two_scale = two_scale
        self.sensor = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 2))
        self.embedding = nn.Linear(size, width, bias=False)
        self.project = nn.Linear(2 * (width + 1), size, bias=False)

    def initial(self, n):
        return self.project.weight.new_zeros(n, self.embedding.out_features + 12)

    def scores(self, h, last, target, q):
        move = (q - last).abs()
        delta = torch.cat(
            [move, move * 10 if self.two_scale else (q - target).abs()], 1
        )
        signal = self.sensor(torch.log1p(1000 * delta))
        context = F.pad(h, (0, 1), value=1.0)
        key = signal.softmax(1).unsqueeze(2) * context.unsqueeze(1)
        return self.project(key.flatten(1)), signal

    def forward(self, chunk, q, state):
        h, last, target = state.split([self.embedding.out_features, 6, 6], dim=1)
        scores, _ = self.scores(h, last, target, q)
        query = hard(scores)
        raw = (query[:, None] @ chunk).squeeze(1)
        return raw, torch.cat([self.embedding(query), q, raw], 1)


class CorrectiveReadout(nn.Module):
    def __init__(self, two_scale=False):
        super().__init__()
        self.propose = nn.Sequential(nn.Linear(2, 96), nn.Tanh())
        self.decode = nn.Linear(4 * 96, 300 * 6, bias=False)
        self.reader = MotionQuery(two_scale=two_scale)

    def chunk(self, cell, site):
        key = cell[:, :, None] * self.propose(site)[:, None, :]
        return self.decode(key.flatten(1)).reshape(len(key), 300, 6)

    def forward(self, cell, site, q, state):
        return self.reader(self.chunk(cell, site), q, state)


class CorrectiveACT(SensorACT):
    """Two neural readouts trained for different contact distributions.

    The wrist embedding updates a two-way categorical memory through the
    same sparse attention used by the base ACT. The brain forget gate resets
    both this memory and the recurrent query on a new goal.
    """

    def __init__(self, core, templates):
        nn.Module.__init__(self)
        self.core = core
        self.register_buffer("templates", templates.detach().clone())
        self.visual = SquareEvidence()
        self.correction = CorrectiveReadout(two_scale=True)
        self.base_width = self.core.initial()[3].shape[1]

    @property
    def adapt(self):
        return self.core.adapt

    @property
    def wrist(self):
        return self.core.wrist

    @property
    def servo(self):
        return self.core.servo

    @property
    def decoder(self):
        return self.core.decoder

    def choose(self, option, q, rgb, face, piece, collection):
        return self.core.choose(option, q, rgb, face, piece, collection[:, :-2])

    def condition(self, *args):
        return self.core.condition(*args)

    def review(self, *args):
        return self.core.review(*args)

    def feedback(self, *args):
        return self.core.feedback(*args)

    def initial(self):
        h = self.core.initial()
        query = self.correction.reader.initial(len(h[3]))
        sensors = torch.cat([h[3], h[3].new_zeros(len(query), 1), query], 1)
        return h[:3] + (sensors,) + h[4:]

    def reference(self, face, kit):
        keys = (kit[:, :, None] * face[:, None, :]).flatten(1)
        values = self.templates.transpose(0, 1).flatten(1)
        return (keys @ values).reshape(len(keys), 4, 3, 24, 24)

    def pickup(self, pair, piece, face, history, collection):
        kit, site = collection[:, :-2], collection[:, -2:]
        mode, z, style, *evidence = self.core.pickup(
            pair, piece, face, history[:, :-1], kit
        )
        # Empty sparse attention batches have no new visual tokens.
        if len(pair):
            view = self.core.attention.fuse(pair)
            logits = self.visual(view, site, self.reference(face, kit), piece)
            confidence = hard(logits)[:, 1:]
        else:
            confidence = history[:, -1:]
        return mode, z, torch.cat([style, confidence], 1), *evidence

    def forward(self, wrist, q, goal, hidden):
        w = self.base_width
        sensors, route, memory = hidden[3].split([w, 1, hidden[3].size(1) - w - 1], 1)
        history = torch.cat([hidden[6], route], 1)
        base = hidden[:3] + (sensors,) + hidden[4:6] + (history,) + hidden[7:]
        site = goal[:, 22:24]
        primary, out = super().forward(wrist, q, torch.cat([goal, site], 1), base)
        extra, query = self.correction(goal[:, 14:18], site, q, memory)
        route = out[6][:, -1:]
        mix = torch.cat([1 - route, route], 1)
        actions = torch.stack([primary, extra], 1)
        command = (mix[:, None] @ actions).squeeze(1)
        sensors = torch.cat([out[3], route, route * query], 1)
        state = out[:3] + (sensors,) + out[4:6] + (out[6][:, :-1],) + out[7:]
        return command, state


class Presence(nn.Module):
    """Object evidence from one attended RGB patch, independent of printing."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 20, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(20, 24, 3, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 2),
        )

    def forward(self, rgb):
        return self.encoder((rgb - 0.5) * 3.0)


class ObservedSquare(SquareEvidence):
    """Factorized joint probability of object presence and suitability."""

    def __init__(self):
        super().__init__()
        self.presence = Presence()

    @staticmethod
    def joint(picture, occupancy):
        p = picture.softmax(1)[:, 1:] * occupancy.softmax(1)[:, 1:]
        return torch.cat([1 - p, p], 1)

    def forward(self, view, site, reference, piece):
        patches = self.patches(view, site)
        tokens = self.signals(patches, reference)
        picture = self.decide(tokens, piece)
        selected = (piece[:, None] @ patches.flatten(2)).reshape_as(patches[:, 0])
        return self.joint(picture, self.presence(selected))


class InvariantPresence(Presence):
    """Classify a held-out quadrant using normalized convolutional features."""

    def __init__(self):
        nn.Module.__init__(self)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 3, 1, 1, bias=False),
            nn.BatchNorm2d(12),
            nn.SiLU(),
            nn.Conv2d(12, 16, 3, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 20, 3, 2, 1, bias=False),
            nn.BatchNorm2d(20),
            nn.SiLU(),
            nn.Conv2d(20, 24, 3, 2, 1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 2),
        )


def attach(net, modules):
    """Install the three trained heads once, independently of catalogue size."""
    if set(modules) != {"picture", "presence", "readout"}:
        raise ValueError("Incomplete corrective ACT weights")
    act = CorrectiveACT(net.act, net.brain.board.prototype)
    visual = ObservedSquare()
    visual.presence = InvariantPresence()
    state = dict(modules["picture"])
    state.update({"presence." + k: v for k, v in modules["presence"].items()})
    visual.load_state_dict(state, assign=True)
    act.visual = visual
    act.correction.load_state_dict(modules["readout"], assign=True)
    net.act = act
    return net.eval()
