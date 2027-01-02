"""Hierarchical RGB controller with availability and partial completion predictions."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.catalogue import (
    CatalogueView,
    ContextInventory,
    Evidence,
    Inventory,
    VisibleAttention,
)
from brain_act.closed import (
    ClosedController,
    MissedGrasp,
    Outcome,
    RecurrentAttention,
    SceneValue,
    SensorACT,
    VisualBrain,
)
from brain_act.history_policy import MotionTokens
from brain_act.neural import hard, mlp


class PartialValue(Outcome):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(4, 12, batch_first=True)


class Destination(SceneValue):
    """Value of a scene token as a first pickup and of each possible destination."""

    def __init__(self, partial=False):
        super().__init__()
        self.score = nn.Linear(5 if partial else 3, 1)
        if partial:
            self.footprint = nn.Embedding(1156, 4 * 165)

    def forward(self, belief, ix, collection, available):
        occupancy = self.support(ix[:, :4])
        membership = (
            belief.unflatten(-1, (collection.shape[-1], 4)).sum(-1)
            @ collection[:, :, None]
        )
        features = torch.stack(
            [
                occupancy,
                occupancy.sum(1, True).expand_as(occupancy),
                membership.expand_as(occupancy),
            ],
            -1,
        )
        if hasattr(self, "footprint"):
            estimates = self.footprint(ix[:, :4]).unflatten(-1, (4, 165))
            risk = (estimates * available[:, :, :, None]).amax(2)
            features = torch.cat(
                [
                    features,
                    risk[..., None],
                    risk.sum(1, True).expand_as(risk)[..., None],
                ],
                -1,
            )
        utility = self.score(features).squeeze(-1) + self.prior
        first = hard(utility.amax(-1))
        logits = (first[:, None] @ utility).squeeze(1)
        where = (logits + self.refine(hard(logits))).softmax(1)
        return torch.cat([self.location(where), first], 1)


class KitBrain(VisualBrain):
    def __init__(self, kits=2):
        super().__init__()
        self.instruction = mlp(96, 96, kits * 6)
        self.goal = mlp(kits * 6 + 4, 80, 14)
        self.view = CatalogueView(kits)
        self.inventory = Inventory()
        self.outcome = PartialValue()
        self.board.prototype = nn.Parameter(torch.zeros(4, kits * 6, 3, 24, 24))
        self.register_buffer("slots", torch.eye(4, 28))

    def initial(self):
        old, fast, slow, quality, optics, _, ref = super().initial()
        if isinstance(self.idle, MotionTokens):
            fast = old.new_zeros(1, self.opportunity.width)
        state = (old, fast, slow, quality, optics, torch.zeros(1, 15), ref)
        if hasattr(self, "binding"):
            return state + (old.new_zeros(1, self.board.prototype.size(1) // 6, 4),)
        return state

    def rest(self, top, first, ref, grid, white):
        if not isinstance(self.idle, MotionTokens):
            return super().rest(top, first, ref, grid, white)
        current = top[:, :, 1::4, 1:97:4]
        ref = ref.index_copy(0, first, current[first])
        return self.idle(current, ref), ref

    def evidence(self, rgb, request=None):
        pair = rgb[:, None].expand(-1, 2, -1, -1, -1)
        if hasattr(self, "prints") or hasattr(self, "sticker_top"):
            if hasattr(self, "prints"):
                keys = self.prints(
                    self.view.appearance.keys, request @ self.binding.aliases
                )
            else:
                face = request.unflatten(1, (-1, 6)).sum(1).argmax(1)
                keys = self.sticker_top[face].squeeze(0)
            _, ix, h, identity, belief = torch.func.functional_call(
                self.view, {"appearance.keys": keys}, (pair,)
            )
        else:
            _, ix, h, identity, belief = self.view(pair)
        logits, number = self.inventory(h, identity)
        return ix, belief, logits, number

    def scan(self, rgb, collection):
        return self.choose_site(collection, *self.evidence(rgb))

    def choose_site(self, collection, ix, belief, logits, number):
        available = collection[:, None] @ logits.sigmoid()
        if isinstance(self.site, Destination):
            site = self.site(belief, ix, collection, available)
        else:
            site = self.site(self.slots[None].expand(len(collection), -1, -1), ix)
        counts = collection[:, None] @ number
        selection = site[:, None, 2:] @ belief
        preference = collection[:, None] @ selection.reshape(
            len(collection), collection.shape[-1], 4
        )
        return torch.cat(
            [site[:, :2], preference[:, 0], available[:, 0], counts[:, 0]], 1
        )

    def observe(self, top, optics, where, active, face, ref, evidence=None):
        grid, white, optics = self.adapt.grid(top, optics)
        first = (1 - active).nonzero()[:, 0]
        if first.numel():
            rgb = self.adapt.sample(top[first], grid[first], white[first])
            scene = self.evidence(rgb, face[first])
            if evidence is not None:
                evidence = evidence.index_copy(0, first, scene[2].sigmoid())
        if evidence is not None:
            face = hard(self.binding(face, evidence))[:, :-1]
        collection = face.unflatten(1, (face.shape[1] // 6, 6)).sum(-1)
        if first.numel():
            where = where.index_copy(
                0, first, self.choose_site(collection[first], *scene)
            )
        window = self.board.window(where[:, :2]).unflatten(1, (96, 24, 2))
        points = F.grid_sample(grid.permute(0, 3, 1, 2), window, align_corners=False)
        samples = self.adapt.sample(top, points.permute(0, 2, 3, 1), white)
        cells = samples.unflatten(2, (4, 24)).transpose(1, 2)
        reference = (face @ self.board.prototype.transpose(0, 1).flatten(1)).reshape(
            -1, 4, 3, 24, 24
        )
        pairs = torch.stack([cells, reference], 2).flatten(0, 1)
        quality = self.board.compare(pairs).sigmoid().reshape(-1, 4)
        idle, ref = self.rest(top, first, ref, grid, white)
        return quality, idle, optics, where, ref, collection, face, evidence

    def forward(self, command, top, memory):
        old, fast, slow, _, optics, where, ref = memory[:7]
        # A learned extra category can leave all registered picture slots empty.
        face = hard(self.instruction(command / 128))[:, : self.board.prototype.size(1)]
        prev = old[:, :4]
        active = prev.sum(1, True)
        matches, idle, optics, where, ref, collection, face, evidence = self.observe(
            top, optics, where, active, face, ref, *memory[7:]
        )
        logits, fast = self.opportunity(torch.cat([idle, active], 1)[:, None], fast)
        write = hard(logits[:, 0])
        x = torch.stack(
            [matches, prev, where[:, 2:6] * (1 - active), where[:, 6:10]], -1
        )
        scores, proposal = self.outcome(x[:, None], slow)
        action = torch.cat([write[:, :1], write[:, 1:] * hard(scores[:, 0])], 1)
        keep = action[:, :1] + action[:, -1:]
        piece = action[:, 1:5]
        fields = self.goal(torch.cat([face, piece], 1)).split([6, 4, 4], 1)
        side, yaw, cell = [hard(f) for f in fields]
        target = torch.cat([piece, side, yaw, F.pad(cell, (0, 4))], 1)
        target = keep * old + (1 - keep) * target
        slow = keep[:, :, None] * slow + (1 - keep[:, :, None]) * proposal
        context = (target, fast * keep, slow, matches, optics, where, ref)
        if evidence is not None:
            context = context + (evidence,)
        goal = torch.cat([target, where[:, :2], collection], 1)
        return self.audit(action, old), goal, context, keep


class KitACT(SensorACT):
    def __init__(self, count, rank, kits=2):
        super().__init__(count, rank)
        self.attention = CatalogueView(kits)
        self.servo = RecurrentAttention(count)
        self.observer = MissedGrasp()

    def pickup(self, pair, piece, face, history, collection):
        attention, ix, features, identity, _ = self.attention(pair)
        att = (
            collection[:, None]
            @ attention.unflatten(1, (collection.shape[-1], 4)).flatten(2)
        ).reshape(len(pair), 4, 28)
        appearance = (
            collection[:, None]
            @ identity.unflatten(2, (collection.shape[-1], 4))
            .transpose(1, 2)
            .flatten(2)
        ).reshape(len(pair), 28, 96)
        mode, z, codes = self.readout(att, ix, features, piece)
        forecast = self.strategy.predict(piece, att, appearance, z)
        intent = hard(self.contact.intent(torch.cat([face, forecast], 1)))
        z, style = self.strategy(
            piece, torch.zeros_like(piece), history, mode, z, codes, intent, piece
        )
        return mode, z, style


def build(weights):
    with torch.device("meta"):
        kits = weights["brain.board.prototype"].size(1) // 6
        act = KitACT(
            weights["act.decoder.queries.weight"].shape[0] // 6,
            weights["act.decoder.factor.weight"].shape[0],
            kits,
        )
        model = ClosedController(act)
        model.brain = KitBrain(kits)
        if "brain.view.appearance.visible.0.weight" in weights:
            model.brain.view.appearance = VisibleAttention(kits)
        if "act.attention.appearance.visible.0.weight" in weights:
            model.act.attention.appearance = VisibleAttention(kits)
        if "act.attention.evidence.0.weight" in weights:
            model.act.attention.evidence = Evidence()
        if "brain.inventory.consensus.0.weight" in weights:
            model.brain.inventory = ContextInventory()
        if weights["brain.site.score.weight"].size(0) == 1:
            model.brain.site = Destination("brain.site.footprint.weight" in weights)
    model.load_state_dict(weights, assign=True)
    return model.eval()


def load(path):
    weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if set(weights) == {"base", "grip", "reliability", "scale"}:
        from grip_fusion import build as fused

        return fused(weights)
    return build(weights)
