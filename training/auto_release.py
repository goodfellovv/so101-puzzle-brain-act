"""Fit variable-duration release poses offline from a frozen demonstration model."""

import time

import torch

from brain_act.autonomous import ReleaseACT, load_grasp
from brain_act.floating import load
from training.auto_reference import OUT, SOURCE, setup
from training.auto_turn import simplify, train_speed, train_track


@torch.no_grad()
def demonstrations(with_jaw=False):
    t = load(SOURCE).act
    dec = t.decoder
    queries = torch.eye(64)[22:58].repeat_interleave(10, dim=0)
    blocks = torch.eye(18)[:10].repeat(36, 1)
    h = dec.expand(dec.decode(queries, blocks)).double()
    coefs = dec.commands(h).reshape(36, 160, 6, 146)[:, :156, :, :]
    weights = coefs[:, :, :, [0, 1, *range(90, 146)]]
    rng = torch.Generator().manual_seed(938114)
    examples = torch.rand(36, 16, 3, generator=rng) * torch.tensor(
        [0.032, 0.172, 6]
    ) + torch.tensor([0.188, -0.086, -3])
    features = torch.cat(
        (
            torch.ones_like(examples[:, :, :1]),
            examples[:, :, 2:],
            dec.location(examples),
        ),
        2,
    )
    y = (
        (features.double() @ weights.flatten(1, 2).transpose(1, 2))
        .unflatten(-1, (156, 6))
        .float()
    )
    good = y[:, 0, 90, 3] > 1
    print("available releases", int(good.sum()), "of 36", flush=True)
    y = y[good]
    # The jaw changes gradually after contact. Subdivide by the full joint curve,
    # including opening events in the sampled examples.
    ids = simplify(y, 0.008)
    print("motion tokens", ids, flush=True)
    m = ReleaseACT(len(ids))
    base = load_grasp(OUT / "u06.pt")
    m.adapt.load_state_dict(base.adapt.state_dict())
    m.wrist.load_state_dict(base.wrist.state_dict())
    m.motor.commands.load_state_dict(base.motor.commands.state_dict())
    m.motor.appearance.load_state_dict(base.motor.appearance.state_dict())
    m.shift.load_state_dict(t.contact.shift.state_dict())
    m.location.load_state_dict(dec.location.state_dict())
    m.poses.weight.copy_(weights[:, ids].flatten(1, 2).transpose(0, 1))
    pred = m.poses(torch.eye(36)[:, None].expand(-1, 16, -1), features).unflatten(
        -1, (len(ids), 6)
    )
    error = float((pred[good] - y[:, :, ids]).abs().max())
    print("maximum error", error, flush=True)
    assert error < 0.002
    jaw = y[:, :, ids, 5].mean((0, 1))
    fingers = torch.where(jaw < 0, 0.299, jaw)
    print("jaw", fingers.numpy().round(4), flush=True)
    scales = []
    for a, b in zip([0] + ids, ids):
        scales.append(y[:, :, a : b + 1, :5].diff(dim=2).abs().amax(-1).quantile(0.9))
    results = m, fingers, torch.stack(scales).clamp(0.004, 0.072)
    if with_jaw:
        fractions = []
        for a, b in zip([0] + ids, ids):
            increments = y[:, :, a : b + 1, 5].diff(dim=2).mean((0, 1))
            amount = increments.sum()
            fraction = 1.0
            if amount > 0.01 and bool((increments > 0.001).all()):
                fraction = float(increments[0] / amount)
            fractions.append(fraction)
        return *results, torch.tensor(fractions)
    return results


def train():
    setup()
    begin = time.monotonic()
    m, fingers, scales = demonstrations()
    train_track(m, fingers)
    train_speed(m.motor.speed, scales)
    torch.save(m.state_dict(), OUT / "u13.pt")
    print("elapsed", round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    train()
