"""Learn candidate returns from randomized intervention histories, without episode scripts."""

import argparse

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import Outcome, VisualBrain
from brain_act.floating import load
from training.closed_data import DATA, OUT, prepare


def histories(rates, n, steps=8):
    # Hidden table properties exist only while generating training outcomes.
    # An unavailable piece looks normal; evidence comes from repeated interventions.
    probability = rates[torch.randint(len(rates), (n, 4))]
    difficult = torch.rand(n, 4) < 0.18
    probability = probability * torch.where(difficult, torch.rand(n, 4) * 0.36, 1.0)
    prior = F.one_hot(torch.randint(4, (n,)), 4).float()
    previous = torch.zeros_like(prior)
    settled = torch.rand(n, 4) < torch.rand(n, 1) * 0.92
    settled[: n // 3] = False
    xs, ys, free = [], [], []
    for _ in range(steps):
        free.append(~settled)
        quality = (settled.float() + 0.115 * torch.randn(n, 4)).clamp(0, 1)
        xs.append(torch.stack([quality, previous, prior], 2))
        # Sample possible consequences for every intervention on the same table.
        ok = torch.rand_like(probability) < probability
        returns = ok.float() - 0.12 - 1.6 * settled.float() + 0.47 * prior
        stop = 2.0 * settled.all(1, True).float() - 1.0
        ys.append(torch.cat([returns, stop], 1))
        # A random behaviour policy avoids an implicit demonstration order.
        proposed = torch.rand(n, 4) - settled.float()
        reuse = (torch.rand(n, 1) < 0.38) & ((previous * settled).sum(1, True) == 0)
        move = F.one_hot((proposed + reuse.float() * previous).argmax(1), 4)
        settled = (settled | (ok & move.bool())) & (torch.rand(n, 4) > 0.016)
        prior = torch.zeros_like(prior)
        previous = move.float()
    return torch.stack(xs, 1), torch.stack(ys, 1), torch.stack(free, 1)


@torch.no_grad()
def check(model, data):
    x, _, free = data
    pred = model(x, torch.zeros(len(x), 4, 12))[0]
    idx = pred.argmax(-1)
    # Ground truth of the training environment before rewards or any noise.
    full = ~free.any(-1)
    valid = torch.cat([free, full[:, :, None]], -1)
    right = valid.gather(-1, idx[:, :, None]).float().mean().item()
    first = idx[: len(x) // 3, 0]
    prefer = (first == x[: len(first), 0, :, 2].argmax(1)).float().mean().item()
    both = (idx[full] == 4).float().mean().item()
    # The last picture is identical. Earlier history is the sole distinction.
    a = torch.zeros(128, 4, 4, 3)
    a[:, :, :, 0] = torch.rand(128, 4, 4) * 0.16
    a[:, 1:, 0, 1] = 1.0
    b = a.clone()
    b[:, 1:3, 0, 1] = 0.0
    b[:, 1:3, 1, 1] = 1.0

    def score(data):
        return model(data, torch.zeros(len(data), 4, 12))[0][:, -1, 0]

    decline = (score(a) < score(b)).float().mean().item()
    perm = torch.tensor([2, 0, 3, 1])
    other = model(x[:, :, perm], torch.zeros(len(x), 4, 12))[0]
    torch.testing.assert_close(
        other,
        torch.cat([pred[:, :, perm], pred[:, :, 4:]], 2),
        rtol=1.0e-4,
        atol=2.0e-6,
    )
    print(
        "valid",
        round(right, 5),
        "stop",
        round(both, 5),
        "start",
        round(prefer, 5),
        "history",
        round(decline, 5),
        flush=True,
    )
    return right >= 0.99 and both >= 0.99 and prefer >= 0.95 and decline >= 0.90


def train(verify=False):
    prepare()
    torch.manual_seed(871126)
    rows = np.load(DATA / "order.npy")
    # Beta smoothing over physical samples for the four candidate locations.
    rates = torch.tensor(
        [
            (rows[rows[:, 0] == i, -1].sum() + 1) / (len(rows[rows[:, 0] == i]) + 2)
            for i in range(4)
        ],
        dtype=torch.float32,
    )
    print("C07 empirical probabilities", rates.tolist())
    m = Outcome()
    evaluation = histories(rates, 512, 12)
    if verify:
        m.load_state_dict(torch.load(OUT / "visual-outcome.pt", weights_only=True))
        if not check(m, evaluation):
            raise RuntimeError("outcome verification failed")
        return
    opt = torch.optim.AdamW(m.parameters(), lr=0.009)
    for it in range(1, 601):
        x, y, _ = histories(rates, 80)
        pred = m(x, torch.zeros(len(x), 4, 12))[0]
        loss = F.mse_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if it % 25 == 0:
            print("update", it, end=" ")
            if check(m, evaluation):
                torch.save(m.state_dict(), OUT / "visual-outcome.pt")
                return
    raise RuntimeError("no valid outcome policy")


def assemble():
    net = load(OUT / "focus.pt")
    brain = VisualBrain()
    # Only the sensory front end and fruit language grounding transfer.
    for field in ("adapt", "view", "site", "board", "idle", "instruction", "goal"):
        getattr(brain, field).load_state_dict(getattr(net.brain, field).state_dict())
    brain.opportunity.load_state_dict(
        torch.load(OUT / "visual-window.pt", weights_only=True)
    )
    brain.outcome.load_state_dict(
        torch.load(OUT / "visual-outcome.pt", weights_only=True)
    )
    net.brain = brain
    torch.save(net.state_dict(), OUT / "visual.pt")
    result = load(OUT / "visual.pt")
    assert type(result.brain) is VisualBrain
    print(
        "parameters",
        sum(p.numel() for p in result.brain.parameters()),
        "brain",
        sum(p.numel() for p in result.act.parameters()),
        "ACT",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    train(args.verify)
    if not args.verify:
        assemble()
