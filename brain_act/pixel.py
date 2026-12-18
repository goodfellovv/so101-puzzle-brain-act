"""Two policies. No simulator, geometry library, trajectories or image processing dependencies."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def tensor(frame):
    return torch.from_numpy(frame).permute(2, 0, 1)[None].float().div(255)


class Attention(nn.Module):
    """Wrist part of ACT. A spatial transformer and dense, auxiliary attention heads."""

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
            nn.Flatten(),
            nn.Linear(3 * 12 * 12, 192),
            nn.GELU(),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Linear(96, 4 * 6 * 4),
        )
        y, x = torch.meshgrid(torch.arange(34), torch.arange(34), indexing="ij")
        self.register_buffer(
            "anchors", torch.stack((x, y), -1).flatten(0, 1).float() * 4 + 13.5
        )
        v = torch.linspace(-8.8, 8.8, 12)
        self.register_buffer(
            "patch", torch.stack(torch.meshgrid(v, v, indexing="xy"), -1)
        )

    def fuse(self, pair):
        p = F.grid_sample(
            pair.flatten(0, 1),
            self.grid.repeat(len(pair), 1, 1, 1),
            align_corners=False,
        )
        return (p.unflatten(0, (-1, 2)) * self.mix.softmax(1)).sum(1)

    def patches(self, img, xy, a):
        c, s = a.cos(), a.sin()
        mat = torch.stack([c, s, -s, c], -1).unflatten(-1, (2, 2))
        grid = self.patch.flatten(0, 1) @ mat + xy.unsqueeze(-2)
        return F.grid_sample(img, (grid - 79.5) / 80, align_corners=False).transpose(
            1, 2
        )

    def candidates(self, pair):
        img = (self.fuse(pair) - 0.55) * 3
        pred = self.propose(img).flatten(2).transpose(1, 2)
        # Sparse self-attention, with learned offsets and a 4-fold angular embedding.
        score, ix = pred[:, :, 0].topk(64, dim=1)
        p = pred.gather(1, ix.unsqueeze(2).expand(-1, -1, 5))
        xy = self.anchors[ix] + 4 * p[:, :, 1:3]
        a = torch.atan2(p[:, :, 4], p[:, :, 3]) / 4
        crops = self.patches(img, xy, a)
        identities = self.identify(crops.flatten(0, 1)).reshape(len(img), 64, 4, 24)
        logp = (
            identities.flatten(2).log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
        )
        logits = score[:, :, None] + logp * 3
        return xy, p[:, :, 3:5], logits

    def forward(self, pair):
        xy, rot, logits = self.candidates(pair)
        att = (logits.transpose(1, 2) * getattr(self, "temperature", 1.5)).softmax(-1)
        return att @ xy, att @ rot, logits.amax(1)


def mlp(d, h, out):
    return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, out))


class Grasp(nn.Module):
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
        ori = self.intent(torch.cat([hot(face, 6), hot(logits.argmax().item(), 24)]))
        code = self.motor(
            torch.cat([hot(cell, 4), hot(ori.argmax().item(), 24), hot(prev, 4)])
        )
        return int(code.argmax()), shift[0, 0]


def hot(index, n):
    return F.one_hot(torch.tensor(index), n).float()


# Motor vocabulary uses one shared decoder. Discrete outputs are internal to ACT.
BLOCK = 16
SCAN, REACH, TURN, PUT, EMPTY, REST = 0, 1, 4, 22, 58, 59
KEEP, SNAP, LOOK, MANIPULATE, RETREAT, FINISH = range(6)


class Decoder(nn.Module):
    """Learned temporal queries and a shared factorized joint-space head."""

    def __init__(self):
        super().__init__()
        self.mode = nn.Embedding(60, 64)
        self.time = nn.Embedding(20, 64)
        self.memory = nn.Parameter(torch.randn(1, 2, 64))
        self.transformer = nn.TransformerDecoderLayer(
            64, 4, 128, dropout=0, batch_first=True
        )
        self.project = nn.Sequential(nn.Linear(64, 1024), nn.GELU())
        self.control = nn.Linear(1024, BLOCK * 6 * 18, bias=False)

    def decode(self, mode, time):
        key = self.mode(mode)[:, None, :]
        context = torch.cat([key, self.memory.expand(len(mode), -1, -1)], 1)
        return self.transformer(self.time(time)[:, None, :] + key, context)[:, 0]

    @staticmethod
    def features(z):
        x, y = z[:, 0], z[:, 2]
        return torch.cat(
            [
                torch.ones_like(z[:, :1]),
                z,
                torch.stack(
                    [
                        x * x,
                        x * y,
                        y * y,
                        x**3,
                        x * x * y,
                        x * y * y,
                        y**3,
                        x**4,
                        x**5,
                        x**6,
                        y**4,
                    ],
                    1,
                ),
            ],
            1,
        )

    def forward(self, token, age, z):
        query = self.decode(torch.tensor([token]), torch.tensor([age // BLOCK]))
        matrix = self.control(self.project(query)).reshape(BLOCK * 6, 18)
        return (matrix @ self.features(z[None])[0]).view(BLOCK, 6)


class Servo(nn.Module):
    """Re-estimate the joint residual from a new wrist image and q every tick."""

    def __init__(self):
        super().__init__()
        self.rgb = mlp(12 * 16 * 3, 64, 32)
        self.qgoal = nn.Linear(6 + 6 + 4 + 6 + 4 + 4, 32)
        self.cross = nn.TransformerDecoderLayer(32, 4, 64, 0.0, batch_first=True)
        self.dq = nn.Linear(32, 6)

    def forward(self, frame, q, goal, u):
        return self.regress(frame[:, :, ::10, ::10], q, goal, u)

    def regress(self, pixels, q, goal, u):
        rgb = self.rgb((pixels - 0.5).flatten(1))
        x = self.qgoal(torch.cat([q, u, goal], -1))
        return self.dq(self.cross(x[:, None], rgb[:, None])[:, 0]).tanh() * 0.006


@dataclass(frozen=True)
class Target:
    cube: int
    face: int
    yaw: int
    cell: int

    def vector(self):
        return torch.cat(
            [hot(self.cube, 4), hot(self.face, 6), hot(self.yaw, 4), hot(self.cell, 4)]
        )


class PixelACT(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.grasp = Grasp()
        self.decoder = Decoder()
        self.servo = Servo()
        self.smoothing = None
        self.region = mlp(1, 32, 3)
        self.event = nn.Linear(8, 6)
        self.register_buffer("bounds", torch.zeros(2, 6))
        self.register_buffer("norm", torch.zeros(3, 2))
        self.register_buffer("basis", torch.zeros(3, 2))
        self.reset()

    def reset(self):
        self.token, self.age = SCAN, 0
        self.prev, self.family = 3, 0
        self.first = self.z = self.residual = None

    def transition(self, rgb, q, goal):
        family = sum(self.token >= i for i in [REACH, TURN, PUT, EMPTY, REST])
        x = torch.cat([hot(family, 6), torch.stack([q[5], q.new_tensor(self.age)])])
        event = int(self.event(x).argmax())
        if self.z is None:
            self.z = q
        if event == SNAP and self.first is None:
            self.first = rgb
        elif event == LOOK:
            xy, rot, _ = self.attention(torch.stack([self.first, rgb], 1))
            p = F.pad(xy[0, goal.cube], (0, 1), value=1) @ self.basis
            r = p.norm()
            region = int(self.region(((r - 0.19) * 10).view(1)).argmax())
            theta = torch.atan2(p[1], p[0])
            c, s = rot[0, goal.cube]
            a = torch.atan2(s, c) - theta * 4
            z = torch.stack(
                [
                    (r - self.norm[region, 0]) / self.norm[region, 1],
                    theta,
                    torch.atan2(a.sin(), a.cos()) / 4,
                ]
            )
            self.z = F.pad(z, (0, 3))
            self.token, self.family, self.age = REACH + region, 2 - region, 0
        elif event == MANIPULATE:
            code, offset = self.grasp(
                rgb[:, :, ::2, ::2], goal.face, goal.cell, self.prev
            )
            if code < 3:
                self.token = TURN + self.family * 3 + code
                self.z = F.pad(q[4:5], (0, 5))
                self.prev, self.family = code, 3 + code
            else:
                self.token = PUT + goal.cell * 9 + self.prev * 3 + code - 3
                self.z = F.pad(offset.view(1), (0, 5))
            self.age = 0
        elif event == RETREAT:
            self.token, self.age, self.z = EMPTY, 0, q
        elif event == FINISH:
            self.token, self.age, self.z = REST, 0, q

    def forward(self, wrist, joints, goal):
        self.transition(wrist, joints, goal)
        out = self.decoder(self.token, self.age, self.z)
        ix = self.age % BLOCK
        delta = self.servo(
            wrist[:, :, ::2, ::2], joints[None], goal.vector()[None], out[ix : ix + 1]
        )
        if self.smoothing is not None:
            rho = self.smoothing.weight[self.token]
            if self.residual is not None:
                delta = (1 - rho) * delta + rho * self.residual
            self.residual = delta
        self.age += 1
        return torch.maximum(
            self.bounds[0], torch.minimum(self.bounds[1], out[ix : ix + 1] + delta)
        )


class Match(nn.Module):
    """Learn a fine alignment score from the face texture, excluding most of its rim."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(9, 20, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(20, 24, 4, 2, 1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, 1, 1),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
        )
        self.head = mlp(384, 80, 4)

    def forward(self, pairs):
        current, reference = pairs[:, :, :, 4:20, 4:20].unbind(1)
        delta = (current - reference) * 4
        return self.head(
            self.encode(torch.cat([delta, delta.abs(), (reference - 0.5) * 2], 1))
        )


class FineAlignment(nn.Module):
    """Face-conditioned linear image features followed by learned confidence."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Parameter(torch.zeros(24, 2 * 3 * 20 * 20, 7))
        self.confidence = mlp(13, 32, 1)

    def inputs(self, pairs):
        d = (pairs[:, 0] - pairs[:, 1])[:, :, 2:22, 2:22].flatten(1)
        return torch.cat([d, d.abs()], 1)

    def features(self, pairs, indices, initial):
        x = self.inputs(pairs)
        z = (x[:, None] @ self.projection[indices]).squeeze(1)
        return torch.cat(
            [
                z.abs(),
                z[:, :2].norm(dim=-1, keepdim=True),
                x.abs().mean(1, keepdim=True) * 20,
                x.square().mean(1, keepdim=True) * 20,
                initial[:, None].clamp(-12, 12) * 0.25,
                initial[:, None].sigmoid(),
                z[:, 3:5].norm(dim=-1, keepdim=True),
            ],
            1,
        )

    def forward(self, pairs, indices, initial):
        return self.confidence(self.features(pairs, indices, initial)).flatten()


class Board(nn.Module):
    """Top vision. Compare each goal embedding to a learned appearance of the cell."""

    def __init__(self):
        super().__init__()
        self.fine = None
        self.match = None
        self.boxes = nn.Parameter(torch.zeros(4, 24, 24, 2))
        self.prototype = nn.Parameter(torch.zeros(4, 6, 3, 24, 24))
        self.verify = mlp(6 * 6 * 3, 64, 1)
        self.motion = mlp(12 * 12 * 3, 64, 2)

    def cells(self, top):
        return (
            F.grid_sample(
                top,
                self.boxes.flatten(0, 1).expand(len(top), -1, -1, -1),
                align_corners=False,
            )
            .unflatten(2, (4, 24))
            .transpose(1, 2)
        )

    def compare(self, pairs):
        if self.match is not None:
            return self.match(pairs)[:, 0]
        d = (pairs[:, 0] - pairs[:, 1]).abs()
        return self.verify(F.avg_pool2d(d, 4).flatten(1) * 12).flatten()

    def forward(self, top, face):
        pair = torch.stack([self.cells(top)[0], self.prototype[:, face]], 1)
        base = self.compare(pair)
        if self.fine is not None:
            base = self.fine(pair, face * 4 + torch.arange(4), base)
        return base.sigmoid()


CONTINUE, ADVANCE, RETRY, SKIP = range(4)


class Tracking(nn.Module):
    """Estimate whether the current target has been sitting still on the table."""

    def __init__(self):
        super().__init__()
        self.visible = mlp(4 * 8 + 4 + 8 * 8 + 12 * 16, 48, 1)

    def features(self, attention, top, cube):
        pair = top[:, None].expand(-1, 2, -1, -1, -1)
        xy, _, logit = attention.candidates(pair)
        peaks = logit.transpose(1, 2).topk(8, dim=2).values
        weight = (logit[:, :, cube] * 8).softmax(-1)
        center = weight[:, None] @ xy
        patch = attention.patches(
            attention.fuse(pair), center, top.new_zeros(len(top), 1)
        )
        detail = patch.reshape(len(top), 3, 12, 12)[:, :, 2:10, 2:10].mean(1)
        view = F.avg_pool2d(top.mean(1, keepdim=True), 20)
        feat = torch.cat(
            [
                peaks.roll(-int(cube), 1).flatten(1).clamp(-8, 8),
                peaks[:, :, 0].sort(1).values.clamp(-8, 8),
                detail.flatten(1),
                view.flatten(1),
            ],
            1,
        )
        return feat, patch.flatten(1)

    def forward(self, attention, top, cube, last):
        feat, patch = self.features(attention, top, cube)
        evidence = self.visible(feat).sigmoid()
        if last is not None:
            evidence = evidence * (-(patch - last).abs().mean() * 12).exp()
        return float(evidence), patch


class PixelBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.order = None
        self.tracking = None
        self.board = Board()
        self.attention = Attention()
        self.instruction = mlp(96, 48, 6)
        self.select = mlp(4 + 4 + 6, 64, 5 + 4 + 6 + 4)
        self.outcome = mlp(5, 48, 4)
        self.reset()

    def reset(self):
        self.target = None
        self.skipped = torch.zeros(4)
        self.age = self.retries = 0
        self.progress = self.success = 0.0
        self.reference = self.location = None
        self.still = 0.0
        self.previous = None

    @staticmethod
    def encode(command):
        seq = list(command.casefold().encode("utf-8")[:96])
        return F.pad(torch.tensor(seq, dtype=torch.float32) / 128, (0, 96 - len(seq)))

    def patch(self, top):
        pair = top[:, None].expand(-1, 2, -1, -1, -1)
        if self.location is None:
            self.location = self.attention(pair)[0][
                :, self.target.cube : self.target.cube + 1
            ]
        img = self.attention.fuse(pair)
        return self.attention.patches(img, self.location, torch.zeros(1, 1)).flatten(1)

    def forward(self, command, top):
        face = int(self.instruction(self.encode(command)).argmax())
        matches = self.board(top, face)
        event = None
        if self.target is not None:
            current = self.patch(top)
            changed = self.board.motion((self.reference - current).abs() * 3).softmax(
                -1
            )[0, 1]
            self.progress = 0.88 * self.progress + 0.12 * float(changed)
            self.success = 0.65 * self.success + 0.35 * float(matches[self.target.cell])
            self.age += 1
            state = torch.tensor(
                [
                    self.age / 50,
                    self.progress,
                    self.success,
                    self.retries / 2,
                    float(changed),
                ]
            )
            if self.tracking is not None:
                idle, self.previous = self.tracking(
                    self.attention, top, self.target.cube, self.previous
                )
                self.still = 0.94 * self.still + 0.06 * idle
                state = torch.cat([state, torch.tensor([self.still])])
            event = int(self.outcome(state).argmax())
            if event == CONTINUE:
                return "continue", self.target
            if event == SKIP:
                self.skipped[self.target.cube] = 1.0
        self.age = 0
        self.progress = self.success = 0.0
        self.location = self.previous = None
        self.still = 0.0
        if event == RETRY:
            self.retries += 1
            action = "retry"
        else:
            self.retries = 0
            if self.order is not None:
                xy = self.attention(top[:, None].expand(-1, 2, -1, -1, -1))[0]
                decision = self.order(
                    xy, torch.cat([matches, self.skipped])[None], hot(face, 6)[None]
                )[0]
            else:
                decision = self.select(torch.cat([matches, self.skipped, hot(face, 6)]))
            obj, cell, side, yaw = [
                int(x.argmax()) for x in decision.split([5, 4, 6, 4])
            ]
            if obj == 4:
                self.target = None
                return "stop", None
            self.target = Target(obj, side, yaw, cell)
            action = "start" if event is None else "skip" if event == SKIP else "next"
        self.reference = self.patch(top)
        return action, self.target


class Policy:
    def __init__(self, brain, act):
        self.brain, self.act = brain, act
        self.reset()

    def reset(self):
        self.brain.reset()
        self.act.reset()
        self.goal = None
        self.decisions = []

    @torch.inference_mode()
    def step(self, command, top, wrist, joints, tick):
        if top is not None:
            event, goal = self.brain(command, tensor(top))
            if event != "continue":
                self.decisions.append(
                    (tick, event, list(vars(goal).values()) if goal else None)
                )
                self.act.reset()
            self.goal = goal
        if self.goal is None:
            return None
        q = torch.as_tensor(joints, dtype=torch.float32)
        return self.act(tensor(wrist), q, self.goal)[0].numpy()


def load(path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    brain, act = PixelBrain(), PixelACT()
    if "order" in weights:
        from brain_act.pixel_order import Order

        brain.order = Order()
    if "board.fine.projection" in weights["brain"]:
        brain.board.fine = FineAlignment()
    if "board.match.head.0.weight" in weights["brain"]:
        brain.board.match = Match()
    if "tracking.visible.0.weight" in weights["brain"]:
        brain.tracking = Tracking()
        brain.outcome = mlp(6, 64, 4)
    brain.load_state_dict(weights["brain"])
    brain.attention.temperature = weights.get("top_temperature", 1.5)
    if "smoothing.weight" in weights["act"]:
        act.smoothing = nn.Embedding(60, 1)
    act.load_state_dict(weights["act"])
    act.attention.temperature = weights.get("temperature", 1.5)
    return Policy(brain.eval(), act.eval())
