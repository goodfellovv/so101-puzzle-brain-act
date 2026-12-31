"""Language, expected outcomes and assembly of a complete two-camera controller."""

import torch
from torch.nn import functional as F

from brain_act import kit
from brain_act.floating import load
from brain_act.neural import text_input
from library_scene import COMMANDS
from training.kit_data import BASE, OUT, prepare


def speech(brain):
    commands = [
        s
        for text in COMMANDS
        for s in (text, text[:-1], text.lower(), text.lower()[:-1])
    ]
    x = torch.cat([text_input(s) for s in commands]) / 128
    label = torch.arange(12).repeat_interleave(4)
    goal, piece = torch.cartesian_prod(torch.arange(12), torch.arange(4)).T
    query = torch.cat([torch.eye(12)[goal], torch.eye(4)[piece]], 1)
    target = [goal % 6, torch.zeros_like(goal), piece]
    opt = torch.optim.AdamW(
        [*brain.instruction.parameters(), *brain.goal.parameters()], lr=0.008
    )
    for it in range(1, 501):
        pred = brain.instruction(x)
        fields = brain.goal(query).split([6, 4, 4], -1)
        if (pred.argmax(1) == label).all() and all(
            (z.argmax(1) == y).all() for z, y in zip(fields, target, strict=True)
        ):
            print("text and goals", it, len(label), len(goal), flush=True)
            return
        loss = F.cross_entropy(pred, label) + sum(
            F.cross_entropy(z, y) for z, y in zip(fields, target, strict=True)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise ValueError("language test failed")


def histories(n, length):
    present = torch.rand(n, 4) < torch.rand(n, 1)
    easy = torch.rand(n, 4) * 0.26 + 0.73
    prob = easy * torch.where(torch.rand(n, 4) < 0.18, torch.rand(n, 4) * 0.3, 1.0)
    prior = torch.eye(4)[torch.randint(4, (n,))]
    visible = (present.float() + torch.randn(n, 4) * 0.076).clamp(0, 1)
    prev = torch.zeros(n, 4)
    done = present & (torch.rand(n, 4) < 0.2)
    xs, ys, valid = [], [], []
    for _ in range(length):
        quality = (done.float() + torch.randn(n, 4) * 0.11).clamp(0, 1)
        x = torch.stack([quality, prev, prior, visible], -1)
        free = present & ~done
        complete = ~free.any(1, True)
        valid.append(torch.cat([free, complete], 1))
        success = (torch.rand_like(prob) < prob) & free
        gain = success.float() - 0.14 - 1.6 * (~free).float() + 0.48 * prior
        stop = 2 * complete.float() - 1
        xs.append(x)
        ys.append(torch.cat([gain, stop], 1))
        select = torch.rand(n, 4) + 2 * free + prev * (torch.rand(n, 1) < 0.34)
        prev = F.one_hot(select.argmax(1), 4).float()
        done = (done | (success & prev.bool())) & (torch.rand(n, 4) > 0.045)
        prior = torch.zeros_like(prior)
    return torch.stack(xs, 1), torch.stack(ys, 1), torch.stack(valid, 1)


@torch.no_grad()
def check(m, data):
    x, _, valid = data
    pick = m(x, torch.zeros(len(x), 4, 12))[0].argmax(-1)
    allowed = valid.gather(2, pick[:, :, None]).float().mean().item()
    stopped = (pick[valid[:, :, -1]] == 4).float().mean().item()
    # Previously correct item falls out while the final one is being placed.
    recover = valid[:, :-1, :, None]
    damaged = valid[:, 1:, :4] & ~recover[:, :, :4, 0]
    required = damaged.any(-1) & (valid[:, 1:, :4].sum(-1) == 1)
    correct = valid[:, 1:].gather(-1, pick[:, 1:, None])[:, :, 0]
    repair = correct[required].float().mean().item()
    print(
        "valid",
        round(allowed, 4),
        "stop",
        round(stopped, 4),
        "repair",
        round(repair, 4),
        "of",
        int(required.sum()),
        flush=True,
    )
    return allowed >= 0.99 and stopped >= 0.99 and repair >= 0.98


def train(m):
    validation = histories(640, 12)
    opt = torch.optim.AdamW(m.parameters(), lr=0.009)
    for it in range(1, 701):
        x, y, _ = histories(96, 8)
        logits, _ = m(x, torch.zeros(len(x), 4, 12))
        loss = F.mse_loss(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 25 == 0:
            print("update", it, end=" ")
            if check(m, validation):
                return
    raise RuntimeError("decision criteria failed")


def read(name):
    return torch.load(OUT / f"{name}.pt", weights_only=True)


def assemble():
    prepare()
    torch.manual_seed(712059)
    base = load(BASE)
    b = kit.KitBrain()
    speech(b)
    train(b.outcome)
    for key in ("adapt", "site", "idle", "opportunity"):
        getattr(b, key).load_state_dict(getattr(base.brain, key).state_dict())
    b.view.load_state_dict(read("view-0"))
    b.inventory.load_state_dict(read("inventory"))
    b.board.window.load_state_dict(base.brain.board.window.state_dict())
    prototypes, verify = read("precise")
    b.board.prototype.data.copy_(prototypes)
    b.board.verify.load_state_dict(verify)
    a = kit.KitACT(
        base.act.servo.score.out_features, base.act.decoder.factor.out_features
    )
    for key in (
        "adapt",
        "wrist",
        "readout",
        "policy",
        "strategy",
        "encode",
        "location",
        "select",
        "servo",
        "observer",
        "decoder",
    ):
        getattr(a, key).load_state_dict(getattr(base.act, key).state_dict())
    a.contact.load_state_dict(read("held"))
    a.attention.load_state_dict(read("view-1"))
    base.brain = b
    base.act = a
    torch.save(base.state_dict(), OUT / "k07.pt")
    result = kit.load(OUT / "k07.pt")
    print(
        "parameters",
        [sum(p.numel() for p in m.parameters()) for m in (result.brain, result.act)],
    )
    state = result.initial()
    with torch.inference_mode():
        blank = torch.zeros(240, 320, 3, dtype=torch.uint8)
        for _ in range(3):
            _event, goal, u, state = result(
                text_input(COMMANDS[6]), blank, blank, torch.zeros(1, 6), state
            )
            assert goal.shape == (1, 26) and u.shape == (1, 6)


if __name__ == "__main__":
    assemble()
