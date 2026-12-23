"""Hard negative training of the visual pause observer on rendered arm motions."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from brain_act.closed import ActivityMemory
from training.closed_acknowledge import traces
from training.closed_data import OUT, prepare
from training.closed_motion import split_training


def examples(clips):
    training = [*range(2, 16), *range(18, 26), *range(29, 41)]
    normal = [clips[i].unfold(0, 112, 1) for i in training]
    flips = [clips[i].unfold(0, 112, 1) for i in range(10, 16)]
    return torch.cat(normal + flips * 4)


def input_pair(x):
    gate = torch.ones_like(x)
    gate[:, 1] = 0
    return torch.stack([x, gate], 2)


def batch(ordinary):
    x, y, _, _ = traces(36)
    # Diversify the camera's sensor noise and quantisation residuals.
    x[:18, :, 0] *= torch.rand((18, 1)) * 0.60 + 0.22
    sample = ordinary[torch.randint(len(ordinary), (28,))]
    sample = sample * (torch.rand((len(sample), 1)) * 0.45 + 0.65)
    a = input_pair(sample)
    return torch.cat([x, a]), torch.cat([y, torch.zeros_like(sample, dtype=torch.long)])


@torch.no_grad()
def measure(model, test, clips):
    x, _, start, ack = test
    y, _ = model(x, torch.zeros(len(x), 12))
    active = y.argmax(2).bool()
    first = active.float().argmax(1)
    early = (first >= start + 20) & (first < ack - 2)
    after = torch.arange(y.size(1))[None, :] > ack[:, None] + 2
    found = int(early[::2].sum())
    short = int(active[1::2].any(1).sum())
    again = int((active & after)[::2].any(1).sum())
    z = pad_sequence(clips, batch_first=True, padding_value=0.1)
    logits, _ = model(input_pair(z), torch.zeros(len(z), 12))
    signals = [i for i, t in enumerate(clips) if logits[i, : len(t)].argmax(1).any()]
    detected = len(set(signals) & {0, 1})
    errors = sorted(set(signals) - {0, 1, 28})
    print(
        "long",
        found,
        "short",
        short,
        "duplicate",
        again,
        "visible stalls",
        detected,
        "false on real motions",
        errors,
        flush=True,
    )
    return (len(errors) + short + max(0, again - 2) + 2 - detected) * 16 + max(
        0, 254 - found
    )


def train():
    prepare()
    clips = split_training()
    ordinary = examples(clips)
    state = torch.load(
        OUT / "combined.pt", weights_only=True, map_location="cpu", mmap=True
    )
    model = ActivityMemory(2)
    prefix = "brain.activity."
    model.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    )
    test = traces(512)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    best = measure(model, test, clips)
    patience = 0
    for it in range(450):
        a, b = batch(ordinary)
        y, _ = model(a, torch.zeros(len(a), 12))
        loss = F.cross_entropy(y.transpose(1, 2), b, weight=torch.tensor([1.0, 1.4]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        if (it + 1) % 25 == 0:
            print("update", it + 1, end=" ")
            score = measure(model, test, clips)
            if score < best:
                best = score
                state.update({prefix + k: v for k, v in model.state_dict().items()})
                torch.save(state, OUT / "patient.pt")
                patience = 0
            else:
                patience += 1
            if score == 0 or patience >= 5:
                break
    print("passed", best == 0, "errors", best)


if __name__ == "__main__":
    train()
