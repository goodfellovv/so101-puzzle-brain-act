"""Train neural recovery after observing an unsuccessful return to rest."""

import torch
from torch.nn import functional as F

from training.neural_core import hot
from training.neural_readout import C


def train(m):
    m.idle.load_state_dict(torch.load(C + "idle.pt", weights_only=True))
    x = torch.rand(2048, 2, dtype=torch.double)
    y = 0.91 * x[:, :1] + 0.09 * x[:, 1:]
    m.idle_history.weight.data.copy_(torch.linalg.lstsq(x, y).solution.T)
    m.idle_history.bias.data.zero_()
    opt = torch.optim.AdamW(m.respond.parameters(), lr=0.019)
    for it in range(650):
        e = torch.randint(5, (384,))
        k = torch.randint(3, (384,))
        e[:192] = 0
        age = torch.rand(384) * 7
        age[:60] = torch.rand(60) * 1.5
        s = torch.rand(384).square()
        h = torch.rand(384)
        h[:192] = torch.rand(192) * 0.45 + 0.55
        y = e.clone()
        fail = (e == 0) & (h > 0.90) & (age > 0.96) & (s < 0.45)
        y[fail] = 2
        y[fail & (k == 2)] = 3
        z = torch.cat([hot(e, 5), hot(k, 3), age[:, None], s[:, None], h[:, None]], 1)
        opt.zero_grad()
        F.cross_entropy(m.respond(z), y).backward()
        opt.step()
    e, k = torch.cartesian_prod(torch.arange(5), torch.arange(3)).T
    for rest in (0.0, 1.0):
        x = torch.cat(
            [hot(e, 5), hot(k, 3), torch.tensor([[2.0, 0.0, rest]]).repeat(len(e), 1)],
            1,
        )
        pred = m.respond(x).argmax(-1)
        print("rest", rest, pred)
        y = e.clone()
        if rest:
            y[:3] = torch.tensor([2, 2, 3])
        assert torch.equal(pred, y)


def run():
    from brain_act.neural import Controller

    torch.manual_seed(98353)
    m = Controller()
    base = torch.load(C + "policy.pt", weights_only=True)
    # A cold run starts the new heads identically to the incremental experiment.
    delta = m.load_state_dict(
        {
            k: v
            for k, v in base.items()
            if not k.startswith(("brain.idle", "brain.respond"))
        },
        strict=False,
    )
    assert not delta.unexpected_keys and all(
        k.startswith(("brain.idle", "brain.respond")) for k in delta.missing_keys
    )
    train(m.brain)
    torch.save(m.state_dict(), C + "feedback.pt")


if __name__ == "__main__":
    run()
