"""Reference-conditioned inference. Only PyTorch modules and two RGB policy networks."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.closed import Camera
from brain_act.kit import KitACT
from brain_act.kit import build as kit_controller
from brain_act.neural import hard


class SharedVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Conv2d(3, 10, 3, 1, 1),
            nn.GroupNorm(5, 10),
            nn.SiLU(),
            nn.Conv2d(10, 8, 3, 1, 1),
        )
        self.classify = nn.Sequential(
            nn.Conv2d(21, 20, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(20, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 40, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(360, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        a, b = x[:, :3], x[:, 3:6]
        left, right = self.encode(torch.cat([a, b])).chunk(2)
        delta = (left - right).abs()
        shared = (left + right) * 0.5
        raw = a - b
        color = raw - raw.mean((-2, -1), True)
        contrast = (a.mean(1, True) - 0.5).abs() + (b.mean(1, True) - 0.5).abs()
        inputs = torch.cat(
            [delta, shared, 4 * color.abs(), contrast, raw.mean(1, True)], 1
        )
        return self.classify(inputs)

    def compare(self, pairs):
        return self(pairs.flatten(1, 2)).flatten()


class Focus(nn.Module):
    """Outputs a displacement and quadrature features relative to live attention."""

    def __init__(self):
        super().__init__()
        self.read = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, 2),
            nn.SiLU(),
            nn.Conv2d(24, 48, 3),
            nn.SiLU(),
            nn.Conv2d(48, 64, 3),
            nn.SiLU(),
            nn.Flatten(),
        )
        self.decode = nn.Sequential(
            nn.Linear(64 * 3 * 3 + 2, 96), nn.SiLU(), nn.Linear(96, 4)
        )

    def forward(self, rgb, initial):
        initial = initial[:, -2:]
        z = self.read(rgb)
        return self.decode(torch.cat([z, initial], 1)) + F.pad(initial, (2, 0))


def feature(rgb, weight):
    # Normalize each learned patch jointly. Use colour and local contrast.
    x = rgb - 0.83 * (rgb * weight).sum(-1, True) / weight.sum()
    c = rgb - rgb.mean(-2, True)
    return F.normalize((torch.cat([x, c], -2) * weight).flatten(-2), dim=-1)


class CommandMemory(nn.Module):
    """Attend over complete UTF-8 prompts registered for each target face."""

    def __init__(self, names):
        super().__init__()
        self.register_buffer("names", names)

    def forward(self, text):
        logits = 2 * F.linear(text, self.names) - self.names.square().sum(-1)
        return logits.unflatten(-1, (-1, 4)).amax(-1)


class GripMemory(nn.Module):
    def __init__(self, reliability):
        super().__init__()
        self.register_buffer("weight", reliability)
        self.register_buffer("bank", torch.zeros(1, 24, 1176), persistent=False)

    def forward(self, crops):
        query = feature(crops[:, :588].unflatten(1, (3, 196)), self.weight)
        return 48 * (self.bank @ query.unsqueeze(-1)).squeeze(-1)


class ReuseGrid(Camera):
    """Reuse the original tensor for a batch with no new camera codes."""

    def grid(self, x, history):
        if (1 - history[:, -1]).nonzero().numel():
            return super().grid(x, history)
        grid, color, _ = history.split([240 * 320 * 2, 39, 1], 1)
        return grid.view(-1, 240, 320, 2), color, history

    @classmethod
    def from_camera(cls, camera):
        with torch.device("meta"):
            m = cls(camera.region, camera.reference)
        m.load_state_dict(camera.state_dict(), assign=True)
        return m


class FocusACT(KitACT):
    """One more neural glimpse centred on the attended wrist features."""

    def confirmation(self, belief, collection, piece):
        return ()

    def pickup(self, pair, piece, face, history, collection):
        if not len(pair):
            empty = collection.new_empty((0, collection.size(1), 4, 2))
            return (
                piece[:, :3],
                piece[:, :3],
                history,
                *self.confirmation(empty, collection, piece),
            )
        rgb = (self.attention.fuse(pair) - 0.55) * 3
        attention, ix, h, identity, belief = self.attention.retrieve(rgb)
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
        glimpses = self.attention.positions[ix] + 4 * h[:, :, 1:3]
        query = (piece[:, None] @ att) @ torch.cat([glimpses, h[:, :, 3:]], -1)
        grid = (self.window + query[:, :, :2].unsqueeze(1) - 79.5) / 80
        patch = F.grid_sample(rgb, grid, padding_mode="zeros", align_corners=False)
        details = self.focus(patch, query[:, 0])
        features = torch.cat(
            [
                h[:, :, :1],
                h[:, :, 1:3] + details[:, None, :2] * 0.5,
                details[:, None, 2:].expand(-1, h.shape[1], -1),
            ],
            -1,
        )
        mode, z, codes = self.readout(att, ix, features, piece)
        forecast = self.strategy.predict(piece, att, appearance, z)
        intent = hard(self.contact.intent(torch.cat([face, forecast], 1)))
        z, style = self.strategy(
            piece, torch.zeros_like(piece), history, mode, z, codes, intent, piece
        )
        return mode, z, style, *self.confirmation(belief, collection, piece)


class MultiViewACT(FocusACT):
    """Use a goal-conditioned wrist projection shared across collections."""

    def contact_view(self, rgb, piece, collection):
        visual = F.avg_pool2d(rgb[:, :, :108, 32:144], 4).flatten(2) * 2 - 1
        query = feature(visual, self.reliability)
        keys = self.memory[collection.argmax(1), piece.argmax(1)]
        logits = 48 * (keys @ query.unsqueeze(-1)).squeeze(-1)
        return logits, self.depth(rgb)

    def depth(self, rgb):
        contact = F.avg_pool2d(rgb[:, :, :96, 40:120].mean(1, True), 4)
        return self.contact.shift((contact - 0.4).flatten(1))


class ResponsiveACT(MultiViewACT):
    """Extend joint memory with the hidden state of a resistance observer."""

    def initial(self):
        old = super().initial()
        return (
            old[:3] + (F.pad(old[3], (0, self.history.memory.hidden_size)),) + old[4:]
        )

    def feedback(self, old, target, previous, q, candidate, refresh, evidence):
        prior, memory = previous[:, :6], previous[:, 6:]
        candidate, refresh = self.observer(
            candidate, refresh, q, prior, target, evidence
        )
        signal, h = self.history(
            target[:, None], prior[:, None], q[:, None], memory[None]
        )
        scores, update = self.revision(
            old, candidate, refresh, hard(signal[:, 0])[:, 1:]
        )
        return hard(scores), hard(update)[:, 1:], torch.cat([q, h[0]], 1)


class ConfirmingACT(ResponsiveACT):
    """Consult the wrist retrieval evidence before accepting the next proposal."""

    def confirmation(self, belief, collection, piece):
        by_kit = (collection[:, :, None, None] * belief).sum(1)
        return (hard((piece[:, :, None] * by_kit).sum(1)),)

    def review(self, option, indices, evidence):
        scores = self.approval(option[indices], evidence)
        return option.index_copy(0, indices, hard(scores))


class PrintedACT(nn.Module):
    def __init__(self, core, memory):
        super().__init__()
        self.core = core
        self.register_buffer("memory", memory)

    def initial(self):
        return self.core.initial()

    def references(self, goal):
        return torch.einsum("bk,bp,kpdf->bdf", goal[:, 24:], goal[:, :4], self.memory)

    def forward(self, wrist, q, goal, hidden):
        return torch.func.functional_call(
            self.core,
            {"contact.read.bank": self.references(goal)},
            (wrist, q, goal, hidden),
        )


def build(state):
    base = state["base"]
    net = kit_controller(base)
    b = net.brain
    kits = state["grip"].size(0)
    if kits < 3 or len(state["names"]) != 24 * kits:
        raise ValueError("Incomplete command memory")
    if "language" in state:
        from brain_act.phrase_policy import ByteAttention, LocalPhrases

        encoder = ByteAttention()
        encoder.load_state_dict(state["language"], assign=True)
        if "alignment" in state:
            from brain_act.ranked_request import GroupRequest, RequestAlignment

            match = RequestAlignment()
            match.load_state_dict(state["alignment"], assign=True)
            b.instruction = GroupRequest(encoder, state["names"], match)
        else:
            b.instruction = LocalPhrases(encoder, state["names"])
    else:
        b.instruction = CommandMemory(state["names"])
    if "binding" in state:
        from brain_act.name_evidence import PictureBinding

        b.binding = PictureBinding(state["names"], state["binding"])
    b.goal[0] = nn.Linear(6 * kits + 4, 80)
    b.goal[0].load_state_dict(state["goal"], assign=True)
    b.view.appearance.keys = nn.Parameter(state["top"])
    b.board.prototype = nn.Parameter(state["prototypes"])
    if "multi" in state:
        from brain_act.placement import PatchVerifier

        b.board.verify = PatchVerifier(b.board.verify)
    else:
        b.board.verify = SharedVerifier()
    b.board.verify.load_state_dict(state["verifier"], assign=True)
    if "relations" in state:
        from brain_act.reliability import Mixture, Relations, Reliability

        branch, gate = Relations(), Reliability()
        branch.load_state_dict(state["relations"], assign=True)
        gate.load_state_dict(state["calibration"], assign=True)
        b.board.verify.judge = Mixture(b.board.verify.judge, branch, gate)
    b.inventory.load_state_dict(state["inventory"], assign=True)
    with torch.device("meta"):
        actuator = MultiViewACT if "multi" in state else FocusACT
        if "resistance" in state:
            actuator = ResponsiveACT
        if "visibility" in state:
            actuator = ConfirmingACT
        act = actuator(
            net.act.decoder.queries.weight.size(0) // 6,
            net.act.decoder.factor.weight.size(0),
            kits,
        )
    act.attention = net.act.attention
    act.load_state_dict(net.act.state_dict(), assign=True)
    if "resistance" in state:
        from brain_act.resistance import History, Revision

        act.history = History()
        act.revision = Revision()
        act.history.load_state_dict(state["resistance"], assign=True)
        act.revision.load_state_dict(state["revision"], assign=True)
    act.attention.appearance.keys = nn.Parameter(state["hand"])
    act.attention.propose.load_state_dict(state["proposal"], assign=True)
    if "margin" in state:
        from brain_act.boundary import Boundary, Margin

        layer = Boundary()
        layer.load_state_dict(state["margin"], assign=True)
        act.attention.propose = Margin(act.attention.propose, layer)
    if "comparison" in state:
        from brain_act.comparison import ComparativeView, Comparison

        vote = Comparison()
        vote.load_state_dict(state["comparison"], assign=True)
        act.attention = ComparativeView(act.attention, vote, state["field"])
    if "visibility" in state:
        from brain_act.availability import AnyVisible, Approval, Visibility

        act.attention.visibility = (
            AnyVisible() if state.get("whole_set") else Visibility()
        )
        act.attention.visibility.load_state_dict(state["visibility"], assign=True)
        act.approval = Approval()
        act.approval.load_state_dict(state["approval"], assign=True)
    act.focus = Focus()
    act.focus.load_state_dict(state["focus"], assign=True)
    if "context_focus" in state:
        from brain_act.pointing import ContextFocus

        act.focus = ContextFocus(act.focus, state["context_focus"])
    if "modulation" in state:
        from brain_act.modulation import ModulatedFocus

        act.focus = ModulatedFocus(act.focus, state["modulation"])
    act.register_buffer("window", state["window"])

    b.adapt = ReuseGrid.from_camera(b.adapt)
    act.adapt = ReuseGrid.from_camera(act.adapt)
    if "multi" in state:
        del act.contact.read
        act.register_buffer("reliability", state["reliability"])
        act.register_buffer("memory", state["grip"])
        net.act = act
    else:
        act.contact.read = GripMemory(state["reliability"])
        net.act = PrintedACT(act, state["grip"])
    if "detail" in state:
        from brain_act.detail import upgrade

        net = upgrade(net, state)
    if "history" in state:
        from brain_act.history_policy import attach as attach_history

        attach_history(net.brain, state["history"])
    if "correction" in state:
        from brain_act.corrective_policy import attach

        net = attach(net, state["correction"])
    if "sticker_keys" in state:
        from brain_act.stickers import attach as attach_stickers

        net = attach_stickers(net, state["sticker_keys"])
    if "layout_banks" in state:
        from brain_act.layout_memory import attach as attach_layouts

        net = attach_layouts(net, state["layout_banks"])
    return net.eval()


def load(path):
    return build(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
