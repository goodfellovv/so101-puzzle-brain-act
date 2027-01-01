"""Dense visual attention in the first top-camera scan. No change to ACT."""

import torch
from torch.nn import functional as F

from contrast_policy import ContrastHead, ContrastView
from reference_policy import build as reference


class DetailView(ContrastView):
    def refine(self, frame, attention):
        bank = self.appearance
        offsets = self.field[None, None] + attention[:, :4, None, None, None, :]
        grid = (offsets.flatten(2, 4) - 79.5) / 80
        rgb = F.grid_sample(frame, grid, align_corners=False)
        z = rgb.unflatten(-1, (4, self.field.size(1), 81)).permute(0, 2, 3, 4, 1, 5)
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


def upgrade(model, state):
    kits = state["grip"].size(0)
    with torch.device("meta"):
        view = DetailView(kits)
        head = ContrastHead()
    view.load_state_dict(model.brain.view.state_dict(), assign=True)
    view.register_buffer("field", state["field"])
    head.load_state_dict(state["detail"], assign=True)
    model.brain.view = view
    model.brain.inventory = head
    return model.eval()


def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return upgrade(reference(state), state)
