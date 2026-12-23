"""Neural assembly with a persistent, predicted two-dimensional destination."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.adapted import FlexibleACT, FlexibleBrain
from brain_act.neural import ActionDecoder, Controller, LocalBoard, hard, initial


class FreeBoard(LocalBoard):
    """Learned spatial transformer conditioned on the brain's own destination."""

    def __init__(self):
        super().__init__()
        del self.boxes
        self.window = nn.Linear(2, 4 * 24 * 24 * 2)

    def forward(self, top, face, site):
        layout = self.window(site).view(-1, 4 * 24, 24, 2)
        crops = F.grid_sample(top, layout, align_corners=False)
        crops = crops.unflatten(2, (4, 24)).transpose(1, 2)
        proto = (face @ self.prototype.transpose(0, 1).flatten(1)).reshape(
            -1, 4, 3, 24, 24
        )
        pairs = torch.stack([crops, proto], 2).flatten(0, 1)
        return self.compare(pairs).sigmoid().reshape(-1, 4)


class FreeDecoder(ActionDecoder):
    """One absolute joint projection for all recurrent queries and destinations."""

    def __init__(self):
        super().__init__()
        self.location = nn.Sequential(nn.Linear(3, 56), nn.Tanh())
        self.commands = nn.Linear(896, 96 * 146, bias=False, dtype=torch.float64)

    def forward(self, token, position, z, visual, q, site):
        evidence = self.appearance(
            torch.cat([visual.softmax(-1), q[:, 5:]], -1)
        ).softmax(-1)
        features = torch.cat([self.encode(z), q], -1)
        destination = self.location(torch.cat([site, z[:, :1]], -1))
        values = torch.cat(
            [
                evidence[:, :1] * features,
                evidence[:, 1:] * features,
                evidence[:, :1] * destination,
            ],
            -1,
        )
        h = self.expand(self.decode(token, position))
        projection = self.commands(h.double()).view(-1, 96, 146)
        return (projection @ values.double().unsqueeze(2)).float().reshape(-1, 16, 6)


class SiteHead(nn.Module):
    """Attention over destination hypotheses with a continuous two-axis readout."""

    def __init__(self):
        super().__init__()
        self.support = nn.Embedding(1156, 165)
        self.utility = nn.Linear(4, 1)
        self.refine = nn.Linear(165, 165, bias=False)
        self.parking = nn.Linear(165, 4, bias=False)
        self.prior = nn.Parameter(torch.zeros(165))
        self.readout = nn.Linear(165, 2, bias=False)
        self.overlap = nn.Sequential(nn.Linear(1, 1), nn.Sigmoid())

    def forward(self, attention, indices, previous):
        evidence = attention @ self.support(indices)
        logits = self.utility(evidence.transpose(1, 2)).squeeze(-1) + self.prior
        new = (logits + self.refine(hard(logits))).softmax(-1)
        old, ready = previous.split([165, 1], 1)
        pointer = ready * old + (1 - ready) * new
        risk = self.overlap(evidence @ pointer.unsqueeze(2))
        return (
            self.readout(pointer),
            risk,
            torch.cat([pointer, torch.ones_like(ready)], 1),
        )


class FreeBrain(FlexibleBrain):
    def __init__(self):
        super().__init__()
        self.board = FreeBoard()
        self.site = SiteHead()
        del self.occupation

    def forward(self, command, top, history):
        top, ref_view = self.adapt(top, history[-2])
        position = history[-1]
        previous, skipped, retries, trace, ref, focus, rest = history[:-2]
        face = hard(self.instruction(command / 128))
        x = self.view.fuse(top[:, None].expand(-1, 2, -1, -1, -1))
        att, ix, _ = self.view.sparse((x - 0.55) * 3)
        center, risk, position = self.site(att, ix, position)
        matches = self.board(top, face, center)
        occupied = risk.expand(-1, -1, 4)
        # Compare tokens under the original visual attention, not arm motion.
        patches = F.avg_pool2d((ref - x).abs(), 2)[:, :, 1:-1, 1:-1]
        delta = F.unfold(patches, 12, stride=2) @ focus[:, :, None]
        change = self.board.motion(delta.squeeze(-1) * 3).softmax(-1)[:, 1:]
        idle = self.idle(F.avg_pool2d(top, 10).flatten(1)).softmax(-1)[:, :1]
        spots = att @ self.temporary.visual(ix)
        vacancy = self.site.parking(position[:, :-1])
        visual = torch.cat(
            [risk, spots[:, :, 1:5] * vacancy[:, None], spots[:, :, 5:]], -1
        )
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
            torch.cat([target, center], 1),
            (
                target,
                skipped,
                retries,
                keep * summary,
                ref,
                focus,
                keep * rest,
                ref_view,
                position,
            ),
            keep,
        )


class FreeACT(FlexibleACT):
    def __init__(self):
        super().__init__()
        self.decoder = FreeDecoder()

    def forward(self, wrist, q, goal, hidden):
        wrist, ref_view = self.adapt(wrist, hidden[-1])
        token, time, z, first, history = hidden[:-1]
        obj, face, _, cell, site = goal.split([4, 6, 4, 8, 2], -1)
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
        chunk = self.decoder(action, block, context, evidence, q, site)
        return (slot[:, None] @ chunk).squeeze(1), (
            action,
            clock,
            context,
            memory,
            history,
            ref_view,
        )


class FreeController(Controller):
    def __init__(self):
        nn.Module.__init__(self)
        self.brain = FreeBrain()
        self.act = FreeACT()

    @staticmethod
    def initial():
        brain, motor = initial()
        return (*brain, torch.zeros(1, 7), torch.zeros(1, 166)), (
            *motor,
            torch.zeros(1, 7),
        )


def load(path):
    w = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if "act.servo.progress.weight" in w:
        from brain_act.closed import from_weights

        return from_weights(w)
    with torch.device("meta"):
        m = FreeController()
    m.load_state_dict(w, assign=True)
    return m.eval()
