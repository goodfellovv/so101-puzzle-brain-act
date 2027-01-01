"""Recurrent visual controller. Only PyTorch layers, no scene, teacher or clock."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.adapted import Appearance
from brain_act.autonomous import InHandPolicy
from brain_act.neural import Contact, Readout, SceneTokens, Strategy, Wrist, hard, mlp


class ServoAttention(nn.Module):
    """Select a query with joint feedback. A pose may last any number of steps."""

    def __init__(self, count, multiscale=True):
        super().__init__()
        self.width = count
        self.next = nn.Linear(count, count, bias=False)
        self.start = nn.Linear(10, count, bias=False)
        self.tags = nn.Linear(count, 3, bias=False)
        self.scales = nn.Linear(6, 12) if multiscale else nn.Identity()
        self.observe = nn.Linear(12 if multiscale else 6, 32)
        self.attend = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
        self.progress = nn.Linear(32, 2)

    def motion(self, signals):
        x = self.scales(signals)
        tokens = self.observe(
            x.tanh() if isinstance(self.scales, nn.Linear) else x
        ).reshape(-1, 2, 16)
        return self.progress(self.attend(tokens).flatten(1))

    def forward(self, query, target, previous, q):
        e = (q - target).abs()
        v = (q - previous).abs()
        pause, mark, last = self.tags(query).split(1, -1)
        features = torch.cat(
            [
                pause,
                e[:, :5].amax(1, True),
                v[:, :5].amax(1, True),
                v[:, 5:],
                q[:, 5:],
                target[:, 5:],
            ],
            1,
        )
        move = hard(self.motion(features))[:, 1:]
        next_pose = hard(self.next(query))
        follow = (1 - move) * query + move * next_pose
        fresh = 1 - query.sum(-1, True)
        return follow, fresh + move * last, move * mark

    def select(self, follow, refresh, option):
        a = (1 - refresh) * follow + refresh * hard(self.start(option))
        return a, a


class RecurrentAttention(nn.Module):
    """Small recurrent query embedding. Re-estimate focus from the live sensors."""

    def __init__(self, count):
        super().__init__()
        self.width = 48
        self.scales = nn.Linear(6, 12)
        self.observe = nn.Linear(12, 32)
        self.attend = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)
        self.progress = nn.Linear(32, 2)
        self.summary = mlp(self.width, 48, 2)
        self.report = mlp(self.width + 2, 64, 4)
        self.gru = nn.GRUCell(2, self.width)
        self.init = nn.Linear(10, self.width)
        self.score = nn.Linear(self.width, count)
        self.values = nn.Linear(count, self.width, bias=False)

    def motion(self, signals):
        sensors = self.observe(self.scales(signals).tanh()).reshape(-1, 2, 16)
        return self.progress(self.attend(sensors).flatten(1))

    def forward(self, history, target, previous, q):
        e = (q - target).abs()
        v = (q - previous).abs()
        context = hard(self.summary(history))[:, 1:]
        signals = torch.cat(
            [
                context,
                e[:, :5].amax(1, True),
                v[:, :5].amax(1, True),
                v[:, 5:],
                q[:, 5:],
                target[:, 5:],
            ],
            1,
        )
        feedback = hard(self.motion(signals))
        events = self.report(torch.cat([history, feedback], 1))
        reset, write = events.split(2, 1)
        return self.gru(feedback, history), hard(reset)[:, 1:], hard(write)[:, 1:]

    def select(self, follow, refresh, option):
        read = (1 - refresh) * follow + refresh * self.init(option)
        attention = self.score(read).softmax(1)
        return self.values(attention), attention


class ChunkReadout(nn.Module):
    """Conditional low-rank chunk decoder with one visual-to-joints projection."""

    def __init__(self, count, rank):
        super().__init__()
        self.factor = nn.Linear(2823, rank, bias=False)
        self.queries = nn.Linear(rank, count * 6, bias=False)
        self.appearance = nn.Linear(4, 2)
        self.joints = nn.Bilinear(2, 13, 6, bias=False)

    def forward(self, state, latent, q, visual):
        chunk = self.queries(latent).unflatten(1, (-1, 6))
        target = (state[:, None] @ chunk).squeeze(1)
        observation = torch.cat([visual.softmax(1), q[:, 5:]], 1)
        evidence = self.appearance(observation).softmax(1)
        features = torch.cat([target, q, torch.ones_like(q[:, :1])], 1)
        return self.joints(evidence, features), target


class Camera(Appearance):
    """Spatial transformer. Lighting and view are episode latents from RGB."""

    @staticmethod
    def initial():
        return torch.zeros(1, 240 * 320 * 2 + 39 + 1)

    def grid(self, x, history):
        # Cache the spatial transformer and palette weights, never the RGB input.
        old, ready = history.split([240 * 320 * 2 + 39, 1], 1)
        new = (1 - ready).nonzero()[:, 0]
        pose, white = self.encode(x[new]).split(3, 1)
        flow = self.flow(pose).reshape(-1, 2, 24, 32)
        grid = self.base + self.resize(flow).permute(0, 2, 3, 1)
        code = (white - 1) * 5
        kernel = self.palette.ink(code) - self.palette.ink(torch.zeros_like(code))
        value = torch.cat([grid.flatten(1), white, kernel], 1)
        cache = old.index_copy(0, new, value)
        grid, color = cache.split([240 * 320 * 2, 39], 1)
        return (
            grid.view(-1, 240, 320, 2),
            color,
            torch.cat([cache, torch.ones_like(ready)], 1),
        )

    def sample(self, x, grid, color):
        view = F.grid_sample(
            x, grid, mode="bicubic", padding_mode="border", align_corners=False
        )
        pixels = view.flatten(2).transpose(1, 2)
        white, kernel = color.split([3, 36], 1)
        base = pixels * white[:, None, :]
        residual = self.palette.basis((base - 0.5) * 5) @ kernel.reshape(-1, 12, 3)
        rgb = (base + 0.1 * residual).clamp(0, 1)
        return rgb.transpose(1, 2).reshape_as(view)


def outer(a, b):
    return (a[:, :, None] * b[:, None, :]).flatten(1)


class TrustPrediction(nn.Module):
    def forward(self, candidate, refresh, q, previous, target, evidence):
        return candidate, refresh


class MissedGrasp(nn.Module):
    """Classify a failed closure from the live wrist image and joint feedback."""

    def __init__(self):
        super().__init__()
        self.confidence = nn.Sequential(
            nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        self.revision = nn.Linear(12, 12)

    def forward(self, candidate, refresh, q, previous, target, evidence):
        x = torch.cat(
            [q[:, 5:], previous[:, 5:], target[:, 5:], evidence.softmax(1)], 1
        )
        missed = hard(self.confidence(x))[:, 1:]
        correction = self.revision(torch.cat([candidate, refresh, missed], 1))
        return hard(correction[:, :10]), hard(correction[:, 10:])[:, 1:]


class SensorACT(nn.Module):
    """Learned attention, skill selection and joint commands from wrist RGB."""

    def __init__(self, count, rank, multiscale=True):
        super().__init__()
        self.adapt = Camera((80, 240, 0, 240), (14, 56, 60, 115))
        self.wrist = Wrist()
        self.attention = SceneTokens()
        self.readout = Readout()
        self.contact = Contact()
        del self.contact.motor
        self.policy = InHandPolicy()
        self.strategy = Strategy()
        self.encode = nn.Sequential(nn.Linear(2, 32), nn.Tanh())
        self.location = nn.Sequential(nn.Linear(3, 56), nn.Tanh())
        self.select = mlp(7, 64, 5)
        self.servo = ServoAttention(count, multiscale)
        self.observer = TrustPrediction()
        self.decoder = ChunkReadout(count, rank)

    def initial(self):
        return tuple(
            torch.zeros(1, n)
            for n in (
                10,
                self.servo.width,
                6,
                6,
                self.decoder.factor.out_features,
            )
        ) + (
            torch.zeros(1, 3, 240, 320),
            torch.zeros(1, 6),
            self.adapt.initial(),
            torch.zeros(1, 3),
        )

    def contact_view(self, rgb, piece, collection):
        return self.contact.vision(rgb)

    def choose(self, option, q, rgb, face, piece, collection=None):
        used = option.sum(1, True)
        scores = hard(self.select(torch.cat([q, used], 1)))
        eye, shift = self.contact_view(rgb, piece, collection)
        relative = hard(self.contact.intent(torch.cat([face, hard(eye)], 1)))
        turns = option[:, 2:5]
        memory = torch.cat([turns, 1 - turns.sum(1, True)], 1)
        values = hard(self.policy(relative, piece, memory))
        return torch.cat(
            [scores[:, :2], scores[:, 2:3] * values, scores[:, 3:]], 1
        ), shift

    def pickup(self, pair, piece, face, history, collection=None):
        att, indices, visual, identity = self.attention(pair)
        mode, z, codes = self.readout(att, indices, visual, piece)
        forecast = self.strategy.predict(piece, att, identity, z)
        intent = hard(self.contact.intent(torch.cat([face, forecast], 1)))
        z, style = self.strategy(
            piece, torch.zeros_like(piece), history, mode, z, codes, intent, piece
        )
        return mode, z, style

    def condition(self, option, old, q, mode, z, shift, site, cell):
        one = torch.ones_like(q[:, :1])
        zero = torch.zeros_like(one)
        initial = torch.cat([one, q], 1)
        grasp = torch.cat([one, z, self.encode(z[:, ::2])], 1)
        roll = q[:, 4:5]
        reorient = torch.cat([one, roll, self.encode(torch.cat([roll, zero], 1))], 1)
        place = torch.cat([one, shift, self.location(torch.cat([site, shift], 1))], 1)
        grip = torch.cat([old[:, 1:2] * mode, old[:, 2:5]], 1)
        new = torch.cat(
            [
                option[:, :1] * initial,
                outer(option[:, 1:2] * mode, grasp),
                outer(outer(grip, option[:, 2:5]), reorient),
                outer(outer(outer(cell, old[:, 2:5]), option[:, 5:8]), place),
                option[:, 8:9] * initial,
                option[:, 9:],
            ],
            1,
        )
        return self.decoder.factor(new)

    def feedback(self, old, target, previous, q, candidate, refresh, evidence):
        candidate, refresh = self.observer(
            candidate, refresh, q, previous, target, evidence
        )
        return candidate, refresh, q

    def review(self, option, indices, *evidence):
        return option

    def forward(self, wrist, q, goal, hidden):
        piece, face, _, cells, site = goal[:, :24].split([4, 6, 4, 8, 2], 1)
        old, state, target, previous, latent, memory, history, optics, prev = hidden
        grid, white, optics = self.adapt.grid(wrist, optics)
        rgb = self.adapt.sample(wrist, grid[:, ::2, ::2], white)
        evidence = self.wrist(rgb)
        follow, refresh, write = self.servo(state, target, previous[:, :6], q)
        candidate, shift = self.choose(old, q, rgb, face, piece, goal[:, 24:])
        candidate, refresh, sensors = self.feedback(
            old, target, previous, q, candidate, refresh, evidence
        )
        option = (1 - refresh) * old + refresh * candidate
        # Sparse visual memory. Only the learned read/write gates allocate full
        # resolution tokens. All frames feed the live wrist and contact encoders.
        read = candidate[:, 1:2] * refresh
        capture = (write + read).nonzero()[:, 0]
        snapshot = self.adapt.sample(wrist[capture], grid[capture], white[capture])
        frame = torch.zeros_like(memory).index_copy(0, capture, snapshot)
        pair = torch.stack([memory, frame], 1)
        memory = memory + write[:, :, None, None] * (frame - memory)
        ids = read.nonzero()[:, 0]
        mode, z, style, *evidence_review = self.pickup(
            pair[ids], piece[ids], face[ids], history[ids], goal[ids, 24:]
        )
        option = self.review(option, ids, *evidence_review)
        state, pose = self.servo.select(follow, refresh, option)
        history = history.index_copy(0, ids, style)
        # Mode and latent are written by visual attention. The other proposals
        # need the previous grasp mode when selecting a regrasp.
        mode = torch.zeros_like(piece[:, :3]).index_copy(0, ids, mode)
        z = torch.zeros_like(mode).index_copy(0, ids, z)
        mode = read * mode + (1 - read) * prev
        update = refresh.nonzero()[:, 0]
        proposal = self.condition(
            option[update],
            old[update],
            q[update],
            mode[update],
            z[update],
            shift[update],
            site[update],
            cells[update, :4],
        )
        latent = latent.index_copy(0, update, proposal)
        command, target = self.decoder(pose, latent, q, evidence)
        return command, (
            option,
            state,
            target,
            sensors,
            latent,
            memory,
            history,
            optics,
            mode,
        )


def load_motor(path):
    w = torch.load(path, weights_only=True, map_location="cpu")
    m = SensorACT(
        w["decoder.queries.weight"].shape[0] // 6,
        w["decoder.factor.weight"].shape[0],
        "servo.scales.weight" in w,
    )
    if "servo.values.weight" in w:
        m.servo = RecurrentAttention(w["servo.values.weight"].size(1))
    if "observer.revision.weight" in w:
        m.observer = MissedGrasp()
    m.load_state_dict(w, assign=True)
    return m.eval()


class SceneValue(nn.Module):
    """Joint utility of an initial piece and an unmarked destination."""

    def __init__(self):
        super().__init__()
        self.support = nn.Embedding(1156, 165)
        self.score = nn.Linear(4, 4)
        self.prior = nn.Parameter(torch.zeros(165))
        self.refine = nn.Linear(165, 165, bias=False)
        self.location = nn.Linear(165, 2, bias=False)

    def forward(self, att, ix):
        occupancy = att @ self.support(ix)
        q = self.score(occupancy.transpose(1, 2)) + self.prior[None, :, None]
        first = hard(q.amax(1))
        logits = (q @ first[:, :, None]).squeeze(2)
        site = (logits + self.refine(hard(logits))).softmax(1)
        return torch.cat([self.location(site), first], 1)


class SceneMemory(nn.Module):
    """Recurrent evidence for ending an attempt. No motor-side inputs."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 12, batch_first=True)
        self.verdict = nn.Linear(12, 2)

    def forward(self, observations, memory):
        states, h = self.gru(observations, memory[None])
        return self.verdict(states), h[0]


class PairedRest(nn.Module):
    """Verify return to the initial arm configuration in the overhead stream."""

    def __init__(self):
        super().__init__()
        self.classify = mlp(60 * 24, 48, 2)

    def forward(self, rgb, ref):
        change = (rgb - ref).abs().mean(1)
        return self.classify(change.flatten(1))


class EventIdentity(nn.Module):
    def forward(self, decision, old, target):
        return decision


class EventReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.output = mlp(7, 24, 6)

    def forward(self, decision, old, target):
        overlap = (old[:, :4] * target[:, :4]).sum(1, True)
        return self.output(torch.cat([decision, overlap], 1))


class AssemblyBrain(nn.Module):
    def __init__(self):
        super().__init__()
        from brain_act.floating import FreeBoard

        self.adapt = Camera((0, 240, 0, 80), (88, 152, 296, 308))
        self.view = SceneTokens()
        self.site = SceneValue()
        self.board = FreeBoard()
        del self.board.motion
        self.idle = mlp(2304, 48, 2)
        self.instruction = mlp(96, 48, 6)
        self.goal = mlp(100, 96, 14)
        self.trace = SceneMemory()
        self.judge = mlp(8, 64, 6)
        self.event = EventIdentity()
        self.recurrent = nn.Linear(6, 4)
        self.history = mlp(9, 24, 3)
        self.penalty = mlp(8, 24, 1)
        self.value = mlp(12, 96, 4)

    def initial(self):
        return tuple(torch.zeros(1, n) for n in (22, 4, 3, 4, 12)) + (
            self.adapt.initial(),
            torch.zeros(1, 6),
            torch.zeros(1, 3, 60, 24),
        )

    def observe(self, top, optics, where, ready, face, ref):
        grid, white, optics = self.adapt.grid(top, optics)
        first = (1 - ready).nonzero()[:, 0]
        frame = self.adapt.sample(top[first], grid[first], white[first])
        att, ix, _, _ = self.view(frame[:, None].expand(-1, 2, -1, -1, -1))
        where = where.index_copy(0, first, self.site(att, ix))
        # Compose the two learned spatial transformers before sampling. The
        # first observation stores the destination, never the board outcome.
        window = self.board.window(where[:, :2]).unflatten(1, (96, 24, 2))
        points = F.grid_sample(grid.permute(0, 3, 1, 2), window, align_corners=False)
        samples = self.adapt.sample(top, points.permute(0, 2, 3, 1), white)
        cells = samples.unflatten(2, (4, 24)).transpose(1, 2)
        prototype = (face @ self.board.prototype.transpose(0, 1).flatten(1)).reshape(
            -1, 4, 3, 24, 24
        )
        pair = torch.stack([cells, prototype], 2).flatten(0, 1)
        confidence = self.board.compare(pair).sigmoid().reshape(-1, 4)
        idle, ref = self.rest(top, first, ref, grid, white)
        return confidence, idle, optics, where, ref

    def rest(self, top, first, ref, grid, white):
        overview = self.adapt.sample(top, grid[:, 1::3, 1::3], white)
        features = F.adaptive_avg_pool2d(overview, (24, 32)).flatten(1)
        idle = self.idle(features).softmax(-1)[:, :1]
        return idle, ref

    def forward(self, command, top, memory):
        old, avoided, attempts, _, h, optics, where, ref = memory
        face = hard(self.instruction(command / 128))
        active = old[:, :4].sum(1, True)
        matches, idle, optics, where, ref = self.observe(
            top, optics, where, active, face, ref
        )
        y, h = self.trace(idle[:, None], h)
        rest = hard(y[:, 0])[:, 1:]
        hit = (matches * old[:, :4]).sum(1, True)
        result = torch.cat(
            [active, rest, hit, matches.amin(1, True), attempts, matches.mean(1, True)],
            1,
        )
        decision = hard(self.judge(result))
        lock, save = self.recurrent(decision).split([2, 2], -1)
        keep = hard(save)[:, 1:]
        x = torch.cat(
            [
                avoided[:, :, None],
                old[:, :4, None],
                decision[:, None].expand(-1, 4, -1),
            ],
            2,
        )
        avoided = self.penalty(x).sigmoid().squeeze(2)
        attempts = hard(self.history(torch.cat([decision, attempts], 1)))
        scores = self.value(
            torch.cat([matches, avoided, (1 - active) * where[:, 2:]], 1)
        )
        piece = hard(scores)
        fields = self.goal(torch.cat([command / 128, piece], 1)).split([6, 4, 4], 1)
        side, yaw, cell = [hard(t) for t in fields]
        candidate = torch.cat([piece, side, yaw, F.pad(cell, (0, 4))], 1)
        target = (hard(lock)[:, None] @ torch.stack([candidate, old], 1)).squeeze(1)
        memory = (target, avoided, attempts, matches, keep * h, optics, where, ref)
        event = self.event(decision, old, target)
        return event.argmax(-1), torch.cat([target, where[:, :2]], 1), memory, keep


class ComparisonBrain(AssemblyBrain):
    def __init__(self):
        super().__init__()
        self.idle = PairedRest()
        self.event = EventReadout()

    def rest(self, top, first, ref, grid, white):
        current = top[:, :, 1::4, 1:97:4]
        ref = ref.index_copy(0, first, current[first])
        return self.idle(current, ref).softmax(1)[:, :1], ref


class ActivityMemory(nn.Module):
    """Trainable temporal evidence of a stalled attempt from overhead video."""

    def __init__(self, signals):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(signals, 8), nn.Tanh())
        self.gru = nn.GRU(8, 12, batch_first=True)
        self.head = nn.Linear(12, 2)

    def forward(self, change, h):
        x = self.encoder(change)
        y, state = self.gru(x, h[None])
        return self.head(y), state[0]


class WatchingBrain(ComparisonBrain):
    def __init__(self, signals=1):
        super().__init__()
        self.activity = ActivityMemory(signals)
        self.signals = signals

    def initial(self):
        history = super().initial()
        return (
            *history[:-1],
            (
                history[-1],
                torch.zeros(1, 3, 80, 106),
                torch.zeros(1, 12),
                torch.ones(1, 1),
            ),
        )

    def rest(self, top, first, ref, grid, white):
        image, last, h, keep = ref
        ready, image = super().rest(top, first, image, grid, white)
        current = top[:, :, 1::3, 2::3]
        change = F.avg_pool2d((current - last).abs(), 6, 3).amax((1, 2, 3))
        inputs = torch.cat([change[:, None], keep], 1)
        logits, h = self.activity(inputs[:, None, : self.signals], h)
        blocked = logits[:, 0].softmax(1)[:, 1:]
        return torch.maximum(ready, blocked), (image, current, h, keep)

    def forward(self, command, top, memory):
        event, goal, state, keep = super().forward(command, top, memory)
        evidence = (*state[-1][:-1], keep)
        return event, goal, (*state[:-1], evidence), keep


class Opportunity(nn.Module):
    """Learn a write gate from the stream of visual return likelihoods."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(2, 16, batch_first=True)
        self.head = mlp(16, 24, 2)

    def forward(self, sequence, hidden):
        features, state = self.gru(sequence, hidden[None])
        return self.head(features), state[0]


class Outcome(nn.Module):
    """Each candidate has the same predictor and its own continuous memory."""

    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(3, 12, batch_first=True)
        self.gain = mlp(12, 24, 1)
        self.finish = mlp(24, 32, 1)

    def forward(self, observations, hidden):
        b, n, k, d = observations.shape
        z = observations.transpose(1, 2).reshape(b * k, n, d)
        y, h = self.cell(z, hidden.reshape(1, b * k, -1))
        tokens = y.reshape(b, k, n, -1).transpose(1, 2)
        stats = torch.cat([tokens.mean(2), tokens.amax(2)], -1)
        return torch.cat(
            [self.gain(tokens).squeeze(-1), self.finish(stats)], -1
        ), h.reshape(b, k, -1)


class VisualBrain(ComparisonBrain):
    """The C37 front end remains a fruit specialist in this pilot."""

    def __init__(self):
        super().__init__()
        for key in (
            "trace",
            "judge",
            "recurrent",
            "history",
            "penalty",
            "value",
            "event",
        ):
            delattr(self, key)
        self.opportunity = Opportunity()
        self.outcome = Outcome()

    def initial(self):
        return (
            torch.zeros(1, 22),
            torch.zeros(1, 16),
            torch.zeros(1, 4, 12),
            torch.zeros(1, 4),
            self.adapt.initial(),
            torch.zeros(1, 6),
            torch.zeros(1, 3, 60, 24),
        )

    @staticmethod
    def audit(action, old):
        # The six legacy log names describe the chosen output. They are never
        # input to either recurrent layer. Switching targets is logged as advance.
        same = (action[:, 1:5] * old[:, :4]).sum(1, True)
        any_old = old[:, :4].sum(1, True)
        requested = action[:, 1:5].sum(1, True)
        labels = torch.cat(
            [
                action[:, :1],
                requested * any_old - same,
                same,
                torch.zeros_like(same),
                requested * (1 - any_old),
                action[:, 5:],
            ],
            1,
        )
        return labels.argmax(-1)

    def forward(self, command, top, memory):
        old, fast, slow, _, optics, where, ref = memory
        face = hard(self.instruction(command / 128))
        prev = old[:, :4]
        active = prev.sum(1, True)
        matches, idle, optics, where, ref = self.observe(
            top, optics, where, active, face, ref
        )
        logits, fast = self.opportunity(torch.cat([idle, active], 1)[:, None], fast)
        write = hard(logits[:, 0])
        inputs = torch.stack([matches, prev, where[:, 2:] * (1 - active)], -1)
        scores, proposal = self.outcome(inputs[:, None], slow)
        action = torch.cat([write[:, :1], write[:, 1:] * hard(scores[:, 0])], 1)
        keep = action[:, :1] + action[:, -1:]
        piece = action[:, 1:5]
        fields = self.goal(torch.cat([command / 128, piece], 1)).split([6, 4, 4], 1)
        side, yaw, cell = [hard(t) for t in fields]
        target = torch.cat([piece, side, yaw, F.pad(cell, (0, 4))], 1)
        target = keep * old + (1 - keep) * target
        slow = keep[:, :, None] * slow + (1 - keep[:, :, None]) * proposal
        context = (target, fast * keep, slow, matches, optics, where, ref)
        return (
            self.audit(action, old),
            torch.cat([target, where[:, :2]], 1),
            context,
            keep,
        )


class ClosedController(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.brain = AssemblyBrain()
        self.act = act

    def initial(self):
        return self.brain.initial(), self.act.initial()

    def forward(self, instruction, top, wrist, q, state):
        context, motor = state
        rgb = top.permute(2, 0, 1)[None].float() / 255
        hand = wrist.permute(2, 0, 1)[None].float() / 255
        event, goal, context, gate = self.brain(instruction, rgb, context)
        memory = (
            tuple(t * gate.view(len(t), *([1] * (t.ndim - 1))) for t in motor[:6])
            + motor[6:]
        )
        u, motor = self.act(hand, q, goal, memory)
        return event, goal, u, (context, motor)


def from_weights(w):
    with torch.device("meta"):
        act = SensorACT(
            w["act.decoder.queries.weight"].size(0) // 6,
            w["act.decoder.factor.weight"].size(0),
        )
        if "act.servo.values.weight" in w:
            act.servo = RecurrentAttention(w["act.servo.values.weight"].size(1))
        m = ClosedController(act)
        if "brain.opportunity.gru.weight_ih_l0" in w:
            m.brain = VisualBrain()
        elif "brain.activity.head.weight" in w:
            m.brain = WatchingBrain(w["brain.activity.encoder.0.weight"].size(1))
        elif "brain.idle.classify.0.weight" in w:
            m.brain = ComparisonBrain()
        if "act.observer.revision.weight" in w:
            m.act.observer = MissedGrasp()
    m.load_state_dict(w, assign=True)
    return m.eval()
