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


class JointProjection(nn.Module):
    """Learned absolute motor projection conditioned on current wrist evidence."""

    def __init__(self, base):
        super().__init__()
        self.speed = base.speed
        self.appearance = base.appearance
        self.commands = nn.Bilinear(12, 13, 6, bias=False)

    def features(self, dynamic, target, q, visual):
        rgb = visual.softmax(-1)
        evidence = self.appearance(rgb).softmax(-1)
        joint = torch.cat((target, q, torch.ones_like(q[:, :1])), 1)
        visual_query = (
            torch.cat((dynamic, rgb, torch.ones_like(rgb[:, :1])), 1)[:, :, None]
            * evidence[:, None, :]
        ).flatten(1)
        return visual_query, joint

    def inputs(self, state, target, q, visual):
        dist = (q[:, :5] - target[:, :5]).abs().amax(1, True)
        dynamic = self.speed(torch.cat((state, dist), -1)).sigmoid()
        return self.features(dynamic, target, q, visual)

    def project(self, dynamic, target, q, visual):
        return self.commands(*self.features(dynamic, target, q, visual))

    def forward(self, state, target, q, visual):
        return self.commands(*self.inputs(state, target, q, visual))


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
    if "motor.commands.weight" in weights:
        model.motor = JointProjection(model.motor)
    model.load_state_dict(weights)
    return model.eval()


class InHandPolicy(nn.Module):
    """Learned values for reorientation and release. A submodule of the ACT."""

    def __init__(self):
        super().__init__()
        self.values = nn.Sequential(
            nn.Linear(32, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 6),
        )

    def forward(self, relative, cell, history):
        return self.values(torch.cat((relative, cell, history), 1))


class InHandVision(nn.Module):
    """Visual orientation and policy values after an unmarked-table grasp."""

    def __init__(self):
        super().__init__()
        from brain_act.neural import Contact

        encoder = Contact()
        self.read = encoder.read
        self.intent = encoder.intent
        self.policy = InHandPolicy()

    def forward(self, frame, face, cell, history):
        from brain_act.neural import hard

        rgb = frame[:, :, ::2, ::2]
        small = torch.nn.functional.avg_pool2d(rgb[:, :, 6:90, 47:131], 6)
        c = small - small.mean(1, keepdim=True)
        eye = self.read(torch.cat([(small - 0.5) * 2, c * 4], 1).flatten(1))
        relative = self.intent(torch.cat((face, hard(eye)), 1))
        return self.policy(hard(relative), cell, history), eye


class TurnACT(nn.Module):
    """Condition a new pose chunk on the initial grasp, selected regrasp and wrist."""

    def __init__(self, size):
        super().__init__()
        self.adapt = Appearance((80, 240, 0, 240), (14, 56, 60, 115))
        self.wrist = Wrist()
        self.encode = nn.Sequential(nn.Linear(2, 32), nn.Tanh())
        self.poses = nn.Bilinear(18, 34, size * 6, bias=False)
        self.track = TrackingAttention(size)
        self.motor = JointProjection(JointAttention(size))

    def features(self, q):
        roll = q[:, 4:5]
        return torch.cat(
            (
                torch.ones_like(roll),
                roll,
                self.encode(torch.cat((roll, torch.zeros_like(roll)), 1)),
            ),
            1,
        )

    def initial(self, q):
        return q.new_zeros(len(q), self.poses.out_features // 6), q, q, q

    def forward(self, wrist, q, grip, turn, optics, hidden):
        state, target, previous, initial = hidden
        raw, events = self.track(state, target, q, previous)
        focus = raw.softmax(-1)
        query = (grip[:, :, None] * turn[:, None, :]).flatten(1)
        chunk = self.poses(query, self.features(initial)).unflatten(1, (-1, 6))
        desired = (focus[:, None] @ chunk).squeeze(1)
        rgb = self.adapt.correct(wrist, optics[:, :6])
        evidence = self.wrist(rgb[:, :, ::2, ::2])
        action = self.motor(focus, desired, q, evidence)
        return action, events[:, 2], (focus, desired, q, initial)


class OrientACT(nn.Module):
    """One recurrent ACT from a table grasp to a learned release intention.

    The skill vocabulary and the initial grasp are architectural priors. A
    completion logit gates the recurrent option memory. The Q policy sees
    current wrist evidence every tick. Both attention heads share one final
    projection to six absolute commands.
    """

    def __init__(self, grasp, turn, value):
        super().__init__()
        self.adapt = grasp.adapt
        self.attention = grasp.attention
        self.readout = grasp.readout
        self.wrist = grasp.wrist
        self.propose = grasp.poses
        self.reorient = turn.poses
        self.encode = turn.encode
        self.first = grasp.track
        self.next = turn.track
        self.value = value
        self.motor = grasp.motor
        self.speed = turn.motor.speed

    def initial(self, q):
        n = len(q)
        return (
            q.new_zeros(n, self.first.embed.in_features),
            q.new_zeros(n, self.next.embed.in_features),
            q,
            q,
            q,
            q.new_zeros(n, 2, 3, 240, 320),
            q.new_zeros(n, 7),
            q.new_zeros(n, 6),
            q.new_zeros(n, 6),
        )

    def forward(self, wrist, q, goal, hidden):
        features, shot, state = self.features(wrist, q, goal, hidden)
        return self.motor.commands(*features), shot, state

    def features(self, wrist, q, goal, hidden):
        from brain_act.neural import hard

        item, face, cell = goal.split((4, 6, 4), 1)
        g, t, target, previous, initial, views, optics, grip, option = hidden
        frame, optics = self.adapt(wrist, optics)
        first, a = self.first(g, target, q, previous)
        other, b = self.next(t, target, q, previous)
        write = a[:, :2].sigmoid()[:, :, None, None, None]
        views = (1 - write) * views + write * frame[:, None]
        att, indices, visual, _ = self.attention(views)
        mode, z, _ = self.readout(att, indices, visual, item)
        # Recurrent attention to the completion scores and the current image.
        active = option.sum(1, True)
        score = (1 - active) * a[:, 2:] + active * b[:, 2:]
        update = hard(torch.cat((torch.zeros_like(score), score), 1))[:, 1:]
        history = torch.cat((option[:, :3], 1 - active), 1)
        values, _ = self.value(frame, face, cell, history)
        contact = torch.cat(((1 - active) * mode, option[:, :3]), 1)
        grip = (1 - update) * grip + update * contact
        option = (1 - update) * option + update * hard(values)
        initial = (1 - update) * initial + update * q
        fresh, _ = self.next(torch.zeros_like(t), q, q, q)
        t = ((1 - update) * other + update * fresh).softmax(1)
        g = first.softmax(1)
        query = (grip[:, :, None] * option[:, None, :3]).flatten(1)
        roll = initial[:, 4:5]
        features = torch.cat(
            (
                torch.ones_like(roll),
                roll,
                self.encode(torch.cat((roll, torch.zeros_like(roll)), 1)),
            ),
            1,
        )
        chunks = self.reorient(query, features).unflatten(1, (-1, 6))
        pickup = (g[:, None] @ self.propose(mode, z)).squeeze(1)
        rotate = (t[:, None] @ chunks).squeeze(1)
        mix = option[:, :3].sum(1, True)
        target = (1 - mix) * pickup + mix * rotate
        evidence = self.wrist(frame[:, :, ::2, ::2])
        dist = (q[:, :5] - target[:, :5]).abs().amax(1, True)
        speed = (1 - mix) * self.motor.speed(
            torch.cat((g, dist), 1)
        ) + mix * self.speed(torch.cat((t, dist), 1))
        action = self.motor.features(speed.sigmoid(), target, q, evidence)
        return (
            action,
            option[:, 3:],
            (g, t, target, q, initial, views, optics, grip, option),
        )


def load_orient(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    grasp = GraspACT(weights["first.embed.weight"].size(1))
    grasp.motor = JointProjection(grasp.motor)
    turn = TurnACT(weights["next.embed.weight"].size(1))
    model = OrientACT(grasp, turn, InHandVision())
    model.load_state_dict(weights)
    return model.eval()


class OpeningBrain(nn.Module):
    """Joint object and free-site choice for the first attempt only."""

    def __init__(self, proposals=33):
        super().__init__()
        self.adapt = Appearance((0, 240, 0, 80), (88, 152, 296, 308))
        self.view = SceneTokens()
        self.support = nn.Embedding(1156, proposals)
        self.value = nn.Linear(4, 4, bias=False)
        self.action = nn.Linear(4 * proposals, 6, bias=False)
        self.instruction = nn.Sequential(
            nn.Linear(100, 96), nn.GELU(), nn.Linear(96, 14)
        )

    def utility(self, att, indices):
        context = att @ self.support(indices)
        return self.value(context.transpose(1, 2))

    def forward(self, command, top):
        from brain_act.neural import hard

        rgb = self.adapt.correct(top, self.adapt.encode(top))
        features = self.view.fuse(rgb[:, None].expand(-1, 2, -1, -1, -1))
        att, indices, _ = self.view.sparse((features - 0.55) * 3)
        scores = self.utility(att, indices).flatten(1)
        item, destination = self.action(hard(scores)).split((4, 2), 1)
        face, yaw, cell = self.instruction(torch.cat((command / 128, item), 1)).split(
            (6, 4, 4), 1
        )
        return hard(item), hard(face), hard(yaw), hard(cell), destination


class NeighborOpening(OpeningBrain):
    """Learned pairwise attention values, trained from sampled opening costs."""

    def __init__(self, proposals=33):
        super().__init__(proposals)
        self.pair = nn.Embedding(1156, 1156)
        self.value = nn.Linear(8, 4)

    def utility(self, att, indices):
        location = att @ self.support(indices)
        rows = self.pair(indices)
        interaction = rows.gather(2, indices[:, None, :].expand(-1, rows.size(1), -1))
        neighborhood = (att @ interaction @ att.transpose(1, 2)).sum(2)
        features = torch.cat(
            (
                location.transpose(1, 2),
                neighborhood[:, None, :].expand(-1, location.size(2), -1),
            ),
            2,
        )
        return self.value(features)


def load_opening(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    cls = NeighborOpening if "pair.weight" in weights else OpeningBrain
    model = cls(weights["support.weight"].shape[1])
    model.load_state_dict(weights)
    return model.eval()


class ReleaseACT(nn.Module):
    """Learned site-conditional release poses and contact memory."""

    def __init__(self, size):
        super().__init__()
        from brain_act.neural import Contact

        self.adapt = Appearance((80, 240, 0, 240), (14, 56, 60, 115))
        self.wrist = Wrist()
        self.shift = Contact().shift
        self.location = nn.Sequential(nn.Linear(3, 56), nn.Tanh())
        self.poses = nn.Bilinear(36, 58, size * 6, bias=False)
        self.track = TrackingAttention(size)
        self.motor = JointProjection(JointAttention(size))

    def initial(self, q):
        return (
            q.new_zeros(len(q), self.track.embed.in_features),
            q,
            q,
            q.new_zeros(len(q), 2),
        )

    def forward(self, wrist, q, cell, site, grip, shot, optics, hidden):
        features, stop, state = self.features(
            wrist, q, cell, site, grip, shot, optics, hidden
        )
        return self.motor.commands(*features), stop, state

    def features(self, wrist, q, cell, site, grip, shot, optics, hidden):
        state, target, previous, contact = hidden
        raw, events = self.track(state, target, q, previous)
        focus = raw.softmax(-1)
        rgb = self.adapt.correct(wrist, optics[:, :6])[:, :, ::2, ::2]
        x = torch.nn.functional.avg_pool2d(
            rgb[:, :, 0:96, 40:120].mean(1, keepdim=True), 4
        )
        visual = self.shift((x - 0.4).flatten(1))
        old, ready = contact.split(1, 1)
        shift = ready * old + (1 - ready) * visual
        contact = torch.cat((shift, torch.ones_like(ready)), 1)
        where = self.location(torch.cat((site, shift), 1))
        feature = torch.cat((torch.ones_like(shift), shift, where), 1)
        key = (
            cell[:, :, None, None] * grip[:, None, :, None] * shot[:, None, None, :]
        ).flatten(1)
        chunk = self.poses(key, feature).unflatten(1, (-1, 6))
        desired = (focus[:, None] @ chunk).squeeze(1)
        action = self.motor.inputs(focus, desired, q, self.wrist(rgb))
        return action, events[:, 2], (focus, desired, q, contact)


def load_release(path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = ReleaseACT(weights["track.embed.weight"].size(1))
    model.load_state_dict(weights)
    return model.eval()


class OneCubeACT(nn.Module):
    """Attention over two learned sets of features before a single joint head."""

    def __init__(self, orient, release):
        super().__init__()
        self.orient = orient
        self.release = release
        assert torch.equal(
            self.orient.motor.commands.weight, self.release.motor.commands.weight
        )
        self.release.motor.commands = self.orient.motor.commands

    def initial(self, q):
        return self.orient.initial(q), self.release.initial(q), q.new_zeros(len(q), 6)

    def forward(self, wrist, q, goal, hidden):
        item, face, _, cell, site = goal.split((4, 6, 4, 4, 2), 1)
        prior, hand, memory = hidden
        query = torch.cat((item, face, cell), 1)
        left, shot, next_state = self.orient.features(wrist, q, query, prior)
        previous = memory[:, 3:].sum(1, True)
        proposed = torch.cat((next_state[-2][:, 3:], shot), 1)
        memory = previous * memory + (1 - previous) * proposed
        grip, shot = memory.split(3, 1)
        weight = shot.sum(1, True)
        slots = tuple(
            previous * old + (1 - previous) * new
            for old, new in zip(hand, self.release.initial(q))
        )
        right, end, hand = self.release.features(
            wrist, q, cell, site, grip, shot, next_state[6], slots
        )
        x, y = tuple((1 - weight) * a + weight * b for a, b in zip(left, right))
        command = self.orient.motor.commands(x, y)
        stop = weight[:, 0] * end
        return command, stop, (next_state, hand, memory)


class FirstAttempt(nn.Module):
    """The first object has a persistent goal. No multi-object or retry policy here."""

    def __init__(self, brain, act):
        super().__init__()
        self.brain = brain
        self.act = act

    def initial(self, q):
        return q.new_zeros(len(q), 20), q.new_zeros(len(q), 1), self.act.initial(q)

    def forward(self, text, top, wrist, q, state):
        previous, ready, memory = state
        proposal = torch.cat(self.brain(text, top), 1)
        goal = (1 - ready) * proposal + ready * previous
        action, stop, memory = self.act(wrist, q, goal, memory)
        return action, stop, (goal, torch.ones_like(ready), memory)


def load_attempt(directory, release="u16", opening="u12"):
    brain = load_opening(directory / f"{opening}.pt")
    act = OneCubeACT(
        load_orient(directory / "u15.pt"), load_release(directory / f"{release}.pt")
    )
    return FirstAttempt(brain, act).eval()
