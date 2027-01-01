"""Visual inventory with separate colour and contrast evidence."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.catalogue import (
    CatalogueView,
    ContextInventory,
    Inventory,
    VisibleAttention,
)


class ContrastView(CatalogueView):
    def __init__(self, kits=3):
        super().__init__(kits)
        self.appearance = VisibleAttention(kits)

    @staticmethod
    def unit(x):
        y = x.unflatten(-1, (3, 81))
        return F.normalize((y - y.mean(-1, True)).flatten(-2), dim=-1, eps=1e-5)

    def retrieve(self, frame):
        attention, ix, features, colour, belief = super().retrieve(frame)
        patches = self.appearance.query(
            frame, self.positions[ix] + 4 * features[:, :, 1:3]
        )
        pixels = patches[..., :243]
        structural = (
            F.linear(self.unit(pixels), self.unit(self.appearance.keys))
            * self.appearance.temp
        )
        texture = (
            structural.amax(-2)
            .transpose(-1, -2)
            .unflatten(-2, (self.appearance.keys.shape[0] // 6, 6))
            .flatten(-2)
        )
        return attention, ix, features, torch.cat([colour, texture], -1), belief


class ContrastHead(ContextInventory):
    def __init__(self):
        super().__init__()
        self.vote[0] = nn.Linear(16, 24)

    @staticmethod
    def signals(vision, identity):
        a, b = identity.split(24, -1)

        def margin(scores):
            z = scores.topk(2, -1).values
            return (z[..., 0] - z[..., 1]) / 10

        features = torch.stack(
            [
                margin(a),
                margin(b),
                ((a + b).amax(-1) - a.amax(-1) - b.amax(-1)) / 10,
                (a.amax(-1) - b.amax(-1)) / 10,
            ],
            -1,
        )
        return torch.cat(
            [Inventory.signals(vision, a), Inventory.signals(vision, b), features], -1
        )


class FragmentHead(ContrastHead):
    def decode(self, signals):
        prior, _ = super().decode(signals)
        logits = self.fragment(signals, prior)
        return logits, self.count(logits.sigmoid().sort(-1).values)


class DetailView(ContrastView):
    def refine(self, frame, attention, field=None):
        field = self.field if field is None else field
        bank = self.appearance
        offsets = field[None, None] + attention[:, :4, None, None, None, :]
        grid = (offsets.flatten(2, 4) - 79.5) / 80
        rgb = F.grid_sample(frame, grid, align_corners=False)
        z = rgb.unflatten(-1, (4, field.size(1), 81)).permute(0, 2, 3, 4, 1, 5)
        vectors = bank.encode(z.flatten(-2))
        color = bank.classify(vectors)
        match = (
            F.linear(self.unit(vectors[..., :243]), self.unit(bank.keys)) * bank.temp
        )
        texture = (
            match.amax(-2)
            .transpose(-1, -2)
            .unflatten(-2, (bank.keys.size(0) // 6, 6))
            .flatten(-2)
        )
        return torch.cat([color, texture], -1)

    @staticmethod
    def merge(identity, detail):
        return torch.cat([detail, identity[:, 4:]], 1)

    def retrieve(self, frame):
        a, ix, h, ident, belief = super().retrieve(frame)
        detail = self.refine(frame, self.positions[ix] + 4 * h[:, :, 1:3])
        return a, ix, h, self.merge(ident, detail), belief


class ParallelView(DetailView):
    def retrieve(self, frame):
        a, ix, h, close, belief = super().retrieve(frame)
        attention = self.positions[ix] + 4 * h[:, :, 1:3]
        extra = self.refine(frame, attention, self.second_field)
        wide = self.merge(close, torch.maximum(close[:, :4], extra))
        return a, ix, h, (close, wide), belief


class JointHead(FragmentHead):
    def forward(self, vision, identity):
        a, b = identity
        small, _ = super().forward(vision, a)
        large, _ = super().forward(vision, b)
        logits = self.pool(torch.stack([small, large], -1))
        return logits, self.count(logits.sigmoid().sort(-1).values)


def upgrade(model, state):
    kits = state["grip"].size(0)
    with torch.device("meta"):
        if "pool" in state:
            view = ParallelView(kits)
            head = JointHead()
        else:
            view = DetailView(kits)
            head = FragmentHead() if "fragment" in state else ContrastHead()
    view.load_state_dict(model.brain.view.state_dict(), assign=True)
    # The wrist comparison and the overhead inventory may learn different
    # attention support. Old packages share the original field.
    view.register_buffer("field", state.get("top_field", state["field"]))
    head.load_state_dict(state["detail"], assign=True)
    if "fragment" in state:
        from brain_act.fragment import FragmentReadout

        head.fragment = FragmentReadout()
        head.fragment.load_state_dict(state["fragment"], assign=True)
    if "pool" in state:
        from brain_act.evidence_pool import EvidencePool

        view.register_buffer("second_field", state["second_field"])
        head.pool = EvidencePool()
        head.pool.load_state_dict(state["pool"], assign=True)
    if "utility" in state:
        from brain_act.utility import CalibratedValue

        model.brain.outcome = CalibratedValue(model.brain.outcome)
        model.brain.outcome.confidence.load_state_dict(state["utility"], assign=True)
    model.brain.view = view
    model.brain.inventory = head
    return model.eval()
