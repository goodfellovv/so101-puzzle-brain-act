"""Neural policy definitions. No simulator, geometry routines or trajectory access."""

import torch
from torch import nn
from torch.nn import functional as F


def mlp(d, h, out):
    return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, out))


def hard(logits):
    return F.one_hot(logits.argmax(-1), logits.shape[-1]).float()


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        self.read = mlp(6 * 14 * 14, 128, 24)
        self.shift = mlp(24 * 20, 96, 1)
        self.intent = mlp(6 + 24, 128, 24)
        self.motor = mlp(4 + 24 + 4, 128, 6)

    def vision(self, frame):
        raw = frame[:, :, 6:90, 47:131]
        small = F.avg_pool2d(raw, 6)
        c = small - small.mean(1, keepdim=True)
        eye = self.read(torch.cat([(small - 0.5) * 2, c * 4], 1).flatten(1))
        contact = F.avg_pool2d(frame[:, :, 0:96, 40:120].mean(1, keepdim=True), 4)
        return eye, self.shift((contact - 0.4).flatten(1))

    def forward(self, frame, face, cell, prev):
        logits, shift = self.vision(frame)
        ori = self.intent(torch.cat([face, hard(logits)], -1))
        code = self.motor(torch.cat([cell, hard(ori), prev], -1))
        return hard(code), shift


class SceneTokens(nn.Module):
    """Fixed receptive fields, sparse learned attention. No coordinate decoding."""

    def __init__(self):
        super().__init__()
        self.grid = nn.Parameter(torch.zeros(2, 160, 160, 2))
        self.mix = nn.Parameter(torch.zeros(1, 2, 1, 160, 160))
        self.propose = nn.Sequential(
            nn.Conv2d(3, 12, 4, 2),
            nn.SiLU(),
            nn.Conv2d(12, 24, 3, 2),
            nn.SiLU(),
            nn.Conv2d(24, 40, 4),
            nn.SiLU(),
            nn.Conv2d(40, 48, 3),
            nn.SiLU(),
            nn.Conv2d(48, 5, 1),
        )
        self.identify = nn.Sequential(
            nn.Linear(3 * 14 * 14, 192),
            nn.GELU(),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Linear(96, 96),
        )

    def fuse(self, pair):
        p = F.grid_sample(
            pair.flatten(0, 1),
            self.grid.repeat(pair.size(0), 1, 1, 1),
            align_corners=False,
        )
        return (p.unflatten(0, (-1, 2)) * self.mix.softmax(1)).sum(1)

    def candidates(self, x):
        pred = self.propose(x).flatten(2).transpose(1, 2)
        score, ix = pred[:, :, 0].topk(48, dim=-1)
        features = pred.gather(1, ix.unsqueeze(2).expand(-1, -1, 5))
        patches = (
            F.avg_pool2d(x, 2)
            .unfold(2, 14, 2)
            .unfold(3, 14, 2)
            .permute(0, 2, 3, 1, 4, 5)
            .flatten(1, 2)
        )
        crop = patches.gather(1, ix[:, :, None, None, None].expand(-1, -1, 3, 14, 14))
        identities = self.identify(crop.flatten(2))
        evidence = identities.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
        att = ((score[:, :, None] + evidence * 3).transpose(1, 2) * 8).softmax(-1)
        return att, ix, features, identities

    def sparse(self, x):
        return self.candidates(x)[:3]

    def forward(self, pair):
        return self.candidates((self.fuse(pair) - 0.55) * 3)


class Wrist(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(30 * 40, 96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, 3),
        )

    def encode(self, x):
        return F.avg_pool2d(x.mean(1, keepdim=True), 4)

    def forward(self, frame):
        return self.net(self.encode(frame))


class Readout(nn.Module):
    """Attention values supervised by low-dimensional codes of joint demonstrations."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(4, 64), nn.Tanh())
        self.keys = nn.Embedding(1156, 69 * 9)
        self.bank = nn.Sequential(nn.Linear(2, 160), nn.Softmax(-1), nn.Linear(160, 1))

    def forward(self, attention, indices, features, request):
        x = features[:, :, 1:]
        values = torch.cat([torch.ones_like(x[:, :, :1]), x, self.encode(x)], -1)
        h = (values.unsqueeze(2) @ self.keys(indices).unflatten(-1, (69, 9))).squeeze(2)
        z = ((request[:, None] @ attention) @ h).squeeze(1)
        mode = hard(z[:, :3])
        codes = self.bank[1](self.bank[0](z[:, 7:9]))
        latent = torch.cat(
            [(mode * z[:, 3:6]).sum(-1, True), z[:, 6:7], self.bank[2](codes)], -1
        )
        return mode, latent, codes


class ActionDecoder(nn.Module):
    """Visual conditioning precedes the only projection to absolute actuator space."""

    def __init__(self):
        super().__init__()
        self.intent = nn.Linear(64, 64, bias=False)
        self.position = nn.Linear(18, 64, bias=False)
        self.memory = nn.Parameter(torch.randn(1, 2, 64))
        self.attend = nn.TransformerDecoderLayer(
            64, 4, 128, dropout=0, batch_first=True
        )
        self.expand = nn.Sequential(nn.Linear(64, 896), nn.GELU())
        self.encoder = nn.Sequential(nn.Linear(2, 32), nn.Tanh())
        self.appearance = nn.Linear(4, 2)
        self.commands = nn.Bilinear(896, 90, 96, bias=False)

    def decode(self, token, position):
        k = self.intent(token)[:, None, :]
        context = torch.cat([k, self.memory.expand(k.shape[0], -1, -1)], 1)
        return self.attend(self.position(position)[:, None, :] + k, context)[:, 0]

    def encode(self, z):
        return torch.cat(
            [torch.ones_like(z[:, :1]), z, self.encoder(z[:, ::2][:, :2])], -1
        )

    def forward(self, token, position, z, visual, q):
        evidence = self.appearance(
            torch.cat([visual.softmax(-1), q[:, 5:6]], -1)
        ).softmax(-1)
        x = torch.cat([self.encode(z), q], -1)
        values = (evidence[:, :, None] * x[:, None, :]).flatten(1)
        h = self.expand(self.decode(token, position))
        dtype = self.commands.weight.dtype
        return (
            self.commands(h.to(dtype), values.to(dtype)).float().unflatten(-1, (16, 6))
        )


class RecurrentQuery(nn.Module):
    """Categorical recurrent cell. Every gate and categorical transition is fitted."""

    def __init__(self):
        super().__init__()
        self.previous = nn.Linear(64, 4)
        self.group = nn.Linear(64, 7)
        self.boundary = mlp(7 + 288 + 1, 80, 7)
        self.query = nn.Linear(7 + 288, 288 + 18 + 16)
        self.cell = mlp(64 + 7 + 3 + 6 + 8, 192, 64)
        self.write = mlp(7 + 6 + 8, 48, 5)
        self.frame = nn.Linear(7, 2)
        self.finger = nn.Linear(6, 6)

    def forward(self, token, time, z, q, cell, visual, code, shift, reach):
        group = hard(self.group(token))
        signal = hard(self.boundary(torch.cat([group, time, q[:, 5:]], -1)))
        clock, block, slot = self.query(torch.cat([signal, time], 1)).split(
            [288, 18, 16], -1
        )
        next_token = hard(self.cell(torch.cat([token, signal, visual, code, cell], -1)))
        gate = hard(self.write(torch.cat([signal, code, cell], -1)))
        values = torch.stack(
            [z, q, F.pad(reach, (0, 3)), self.finger(q), F.pad(shift, (0, 5))], 1
        )
        context = (gate[:, None] @ values).squeeze(1)
        return (
            next_token,
            hard(clock),
            context,
            hard(block),
            hard(slot),
            hard(self.frame(signal)),
        )


class Strategy(nn.Module):
    """Slow recurrent preferences survive a reset of the movement context."""

    def __init__(self):
        super().__init__()
        self.preference = mlp(11, 48, 2)
        self.route = mlp(6, 32, 3)
        self.variants = nn.Linear(160, 2)

        self.forecast = mlp(26, 128, 24)
        self.direction = nn.Linear(1, 2)
        self.effort = mlp(32, 96, 2)

    def predict(self, obj, attention, identities, latent):
        appearance = identities.softmax(-1).unflatten(-1, (4, 24)).sum(2)
        token = (obj[:, None] @ attention @ appearance).squeeze(1)
        return hard(self.forecast(torch.cat([hard(token), latent[:, 1:]], -1)))

    def forward(self, obj, token, history, mode, latent, codes, intent, cell):
        active = token.sum(-1, True)
        style = hard(self.preference(torch.cat([obj, history, active], -1)))
        direction = hard(self.direction(latent[:, 2:]))
        choice = hard(self.effort(torch.cat([intent, cell, direction, style], -1)))
        routing = hard(self.route(torch.cat([mode, choice, latent[:, 2:]], -1)))
        values = torch.cat([latent[:, 2:], self.variants(codes)], -1)
        feature = (routing * values).sum(-1, True)
        return torch.cat([latent[:, :2], feature], -1), torch.cat([obj, style], -1)


class NeuralACT(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = SceneTokens()
        self.contact = Contact()
        self.readout = Readout()
        self.wrist = Wrist()
        self.core = RecurrentQuery()
        self.decoder = ActionDecoder()
        with torch.random.fork_rng(devices=[]):
            self.strategy = Strategy()

    def forward(self, wrist, q, goal, hidden):
        token, time, z, first, history = hidden
        obj, face, _, cell = goal.split([4, 6, 4, 8], -1)
        rgb = wrist[:, :, ::2, ::2]
        pair = torch.stack([first, wrist], 1)
        att, indices, features, identity = self.attention(pair)
        plan, latent, codes = self.readout(att, indices, features, obj)
        forecast = self.strategy.predict(obj, att, identity, latent)
        intent = hard(self.contact.intent(torch.cat([face, forecast], -1)))
        reach, history = self.strategy(
            obj, token, history, plan, latent, codes, intent, obj
        )
        evidence = self.wrist(rgb)
        code, offset = self.contact(rgb, face, obj, hard(self.core.previous(token)))
        action, clock, context, block, slot, record = self.core(
            token, time, z, q, cell, plan, code, offset, reach
        )
        memory = (record[:, :, None, None, None] * pair).sum(1)
        chunk = self.decoder(action, block, context, evidence, q)
        return (slot[:, None] @ chunk).squeeze(1), (
            action,
            clock,
            context,
            memory,
            history,
        )


class Board(nn.Module):
    """Top vision. Compare each goal embedding to a learned appearance of the cell."""

    def __init__(self):
        super().__init__()
        self.boxes = nn.Parameter(torch.zeros(4, 24, 24, 2))
        self.prototype = nn.Parameter(torch.zeros(4, 6, 3, 24, 24))
        self.verify = mlp(6 * 6 * 3, 64, 1)
        self.motion = mlp(12 * 12 * 3, 64, 2)

    def cells(self, top):
        return (
            F.grid_sample(
                top,
                self.boxes.flatten(0, 1).expand(top.shape[0], -1, -1, -1),
                align_corners=False,
            )
            .unflatten(2, (4, 24))
            .transpose(1, 2)
        )

    def compare(self, pairs):
        d = (pairs[:, 0] - pairs[:, 1]).abs()
        return self.verify(F.avg_pool2d(d, 4).flatten(1) * 12).flatten()

    def forward(self, top, face):
        prototypes = (face @ self.prototype.transpose(0, 1).flatten(1)).reshape(
            -1, 4, 3, 24, 24
        )
        pairs = torch.stack([self.cells(top), prototypes], 2).flatten(0, 1)
        return self.compare(pairs).sigmoid().reshape(-1, 4)


class LocalBoard(Board):
    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            super().__init__()
        self.verify = nn.Sequential(
            nn.Conv2d(9, 16, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 48, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            mlp(432, 64, 1),
        )

    def compare(self, pairs):
        a, b = pairs.unbind(1)
        return self.verify(torch.cat([a, b, (a - b) * 4], 1)).flatten()


EVENTS = ("continue", "advance", "retry", "skip", "start", "stop")


class Temporary(nn.Module):
    """Learned intermediate-cell decisions and top-view confirmation."""

    def __init__(self):
        super().__init__()
        self.visual = nn.Embedding(1156, 9)
        self.request = mlp(12, 96, 5)
        self.vacancy = mlp(4, 48, 1)
        self.assign = mlp(14, 64, 13)
        self.confirm = mlp(3, 32, 2)

    def reached(self, visual, previous, idle):
        region = (previous[:, None, :4] @ visual[:, :, 5:]).squeeze(1)
        location = previous[:, 18:]
        present = (region * location).sum(-1, True)
        x = torch.cat([present, location.sum(-1, True), idle], -1)
        return hard(self.confirm(x))[:, 1:]

    def forward(self, visual, matches, skipped, choice):
        request = hard(self.request(torch.cat([visual[:, :, 0], matches, skipped], -1)))
        clear = hard(self.vacancy(visual[:, :, 1:5].transpose(1, 2)).squeeze(-1))
        obj, cell = self.assign(torch.cat([choice, request, clear], -1)).split(
            [5, 8], -1
        )
        return hard(obj), hard(cell)


class Brain(nn.Module):
    """Attend to the goal in the top image. All recurrent writes are neural gates."""

    def __init__(self):
        super().__init__()
        self.instruction = mlp(96, 48, 6)
        self.view = SceneTokens()
        self.board = Board()
        self.occupation = nn.Embedding(1156, 4)
        self.select = mlp(24, 64, 5)
        self.goal = mlp(11, 48, 14)
        self.trace = nn.Linear(5, 3)
        self.outcome = mlp(8, 64, 5)
        self.omit = mlp(7, 24, 2)
        self.attempt = mlp(8, 32, 3)
        self.retain = nn.Linear(5, 4)
        self.emit = mlp(6, 24, 6)
        # Keep the new vision head independent of the original training seeds.
        with torch.random.fork_rng(devices=[]):
            self.idle = mlp(3 * 24 * 32, 48, 2)
            self.idle_history = nn.Linear(2, 1)
            self.respond = mlp(11, 48, 5)
            self.temporary = Temporary()

    def forward(self, command, top, history):
        previous, skipped, retries, trace, ref, focus, rest = history
        face = hard(self.instruction(command / 128))
        matches = self.board(top, face)
        x = self.view.fuse(top[:, None].expand(-1, 2, -1, -1, -1))
        att, ix, _ = self.view.sparse((x - 0.55) * 3)
        occupied = att @ self.occupation(ix)
        # Compare tokens under the original visual attention, not arm motion.
        patches = F.avg_pool2d((ref - x).abs(), 2)[:, :, 1:-1, 1:-1]
        delta = F.unfold(patches, 12, stride=2) @ focus[:, :, None]
        change = self.board.motion(delta.squeeze(-1) * 3).softmax(-1)[:, 1:]
        idle = self.idle(F.avg_pool2d(top, 10).flatten(1)).softmax(-1)[:, :1]
        visual = att @ self.temporary.visual(ix)
        hit = (matches * previous[:, 14:18]).sum(-1, True)
        hit = hit + self.temporary.reached(visual, previous, idle)
        summary = self.trace(torch.cat([trace, change, hit], 1))
        obj = previous[:, :4]
        decision = hard(
            self.outcome(torch.cat([summary, retries, change, obj.sum(-1, True)], 1))
        )
        rest = self.idle_history(torch.cat([rest, idle], 1))
        decision = hard(
            self.respond(
                torch.cat([decision, retries, summary[:, :1], summary[:, 2:3], rest], 1)
            )
        )
        omit = self.omit(
            torch.cat(
                [
                    decision[:, None].expand(-1, 4, -1),
                    obj[:, :, None],
                    skipped[:, :, None],
                ],
                -1,
            )
        )
        skipped = hard(omit)[:, :, 1]
        scores = self.select(torch.cat([occupied.flatten(1), matches, skipped], 1))
        choice, cell = self.temporary(visual, matches, skipped, hard(scores))
        fields = self.goal(torch.cat([choice, face], 1)).split([4, 6, 4], -1)
        _, side, yaw = [hard(f) for f in fields]
        candidate = torch.cat([choice[:, :4], side, yaw, cell], 1)
        lock, save = self.retain(decision).split([2, 2], -1)
        target = (hard(lock)[:, None] @ torch.stack([candidate, previous], 1)).squeeze(
            1
        )
        keep = hard(save)[:, 1:]
        weights = (target[:, None, :4] @ att).squeeze(1)
        new_focus = focus.new_zeros(focus.shape).scatter(1, ix, weights)
        focus = (hard(save)[:, None] @ torch.stack([new_focus, focus], 1)).squeeze(1)
        ref = (
            hard(save)[:, None] @ torch.stack([x.flatten(1), ref.flatten(1)], 1)
        ).reshape_as(x)
        retries = hard(self.attempt(torch.cat([decision, retries], 1)))
        event = self.emit(torch.cat([decision, choice[:, 4:]], 1)).argmax(-1)
        return (
            event,
            target,
            (target, skipped, retries, keep * summary, ref, focus, keep * rest),
            keep,
        )


def initial():
    brain = (
        torch.zeros(1, 22),
        torch.zeros(1, 4),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 3, 160, 160),
        torch.zeros(1, 1156),
        torch.zeros(1, 1),
    )
    motor = (
        torch.zeros(1, 64),
        torch.zeros(1, 288),
        torch.zeros(1, 6),
        torch.zeros(1, 3, 240, 320),
        torch.zeros(1, 6),
    )
    return brain, motor


def text_input(command):
    return torch.tensor(
        list(command.encode("utf8")[:96].ljust(96, b"\0")), dtype=torch.float32
    )[None]


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.brain = Brain()
        self.act = NeuralACT()

    def forward(self, instruction, top, wrist, q, state):
        context, motor = state
        rgb = top.permute(2, 0, 1)[None].float() / 255
        hand = wrist.permute(2, 0, 1)[None].float() / 255
        event, goal, context, gate = self.brain(instruction, rgb, context)
        memory = tuple(t * gate.reshape(1, 1) for t in motor[:4]) + motor[4:]
        u, motor = self.act(hand, q, goal, memory)
        return event, goal, u, (context, motor)


def load(path):
    net = Controller()
    state = torch.load(path, weights_only=True, map_location="cpu")
    # Checkpoint format is selected once, before the first observation.
    boards = {2: Board, 4: LocalBoard}
    with torch.random.fork_rng(devices=[]):
        net.brain.board = boards[state["brain.board.verify.0.weight"].ndim]()
    net.load_state_dict(state, assign=True)
    return net.eval()
