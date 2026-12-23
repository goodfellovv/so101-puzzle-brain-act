"""Fit sensor-conditioned queries from a teacher. Never imported for inference."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import SensorACT
from brain_act.floating import load
from training.auto_reference import SOURCE
from training.closed_data import OUT, prepare
from training.neural_core import fit


@torch.no_grad()
def extract(t):
    # All block/slot indices belong to the teacher only.
    decoder = t.decoder
    groups = [
        ([0], 80, list(range(7))),
        ([1, 2, 3], 145, [0, 1, 2, 3, *range(7, 39)]),
        (
            [*range(10, 13), *range(7, 10), *range(4, 7), *range(13, 22)],
            288,
            [0, 1, *range(7, 39)],
        ),
        (list(range(22, 58)), 156, [0, 1, *range(90, 146)]),
        ([58], 52, list(range(7))),
        ([59], 16, [0]),
    ]
    n = 48
    ones = torch.ones(n, 1)
    q = torch.randn(n, 6)
    pose = torch.cat([ones, q], 1)
    z = torch.rand(n, 3) * 2 - 1
    roll = torch.rand(n, 1) * 5 - 2.5
    site = torch.rand(n, 3) * torch.tensor([0.032, 0.172, 7]) + torch.tensor(
        [0.188, -0.086, -3.5]
    )
    features = [
        pose,
        torch.cat([ones, z, decoder.encoder(z[:, ::2])], 1),
        torch.cat([ones, roll, decoder.encoder(F.pad(roll, (0, 1)))], 1),
        torch.cat([ones, site[:, 2:], decoder.location(site)], 1),
        pose,
        ones,
    ]
    for (codes, length, ids), x in zip(groups, features, strict=True):
        blocks = (length + 15) // 16
        token = torch.eye(64)[codes].repeat_interleave(blocks, 0)
        block = torch.eye(18)[:blocks].repeat(len(codes), 1)
        h = decoder.expand(decoder.decode(token, block))
        w = decoder.commands(h.double()).reshape(len(codes), -1, 6, 146)[
            :, :length, :, ids
        ]
        y = (w.flatten(1, 2) @ x.double().T).unflatten(1, (length, 6))
        gap = y.diff(dim=1).abs().amax(2).mean((0, 2))
        keep = torch.cat(
            [torch.zeros(1, dtype=torch.long), torch.where(gap > 0.00055)[0] + 1]
        )
        lengths = torch.diff(torch.cat([keep, torch.tensor([length])]))
        # Learn content bases across the demonstrations, sharing coefficients
        # across actions. Duplicate targets contribute a settling observation.
        z = w[:, keep].permute(1, 2, 0, 3).reshape(len(keep) * 6, -1).numpy()
        u, s, v = np.linalg.svd(z, full_matrices=False)
        r = max(int((s > 2e-6).sum()), 1)
        p = torch.tensor(u[:, :r]).float()
        b = torch.tensor(s[:r, None] * v[:r]).float()
        estimated = (p @ b).reshape(len(keep), 6, len(codes), -1).permute(2, 0, 1, 3)
        difference = (estimated.double() - w[:, keep]) @ x.double().T
        print(
            "proposals",
            codes[0],
            "observations",
            len(keep),
            "dwell",
            torch.where(lengths >= 3)[0].tolist(),
            "rank",
            r,
            "max err",
            round(float(difference.abs().max()), 7),
        )
        yield p, b, lengths, y[:, keep].float()


@torch.no_grad()
def transfer(net, t, groups):
    for name in ["wrist", "strategy", "readout", "attention"]:
        getattr(net, name).load_state_dict(getattr(t, name).state_dict())
    net.contact.load_state_dict(
        {k: v for k, v in t.contact.state_dict().items() if not k.startswith("motor.")}
    )
    net.adapt.load_state_dict(torch.load(OUT / "wrist.pt", weights_only=True))
    policy, choose = torch.load(OUT / "strategy.pt", weights_only=True)
    net.policy.load_state_dict(policy)
    net.strategy.effort.load_state_dict(choose)
    net.encode.load_state_dict(t.decoder.encoder.state_dict())
    net.location.load_state_dict(t.decoder.location.state_dict())
    net.decoder.appearance.load_state_dict(t.decoder.appearance.state_dict())
    nr = sum(len(x[2]) for x in groups)
    # Shuffle query embeddings. Train associative attention with adjacent
    # demonstration pairs, never a tick label or requested duration.
    perm = torch.randperm(nr)
    poses = torch.block_diag(*(x[0] for x in groups)).reshape(nr, 6, -1)
    net.decoder.queries.weight.copy_(poses[perm].flatten(0, 1))
    net.decoder.factor.weight.copy_(torch.block_diag(*(x[1] for x in groups)))
    cursor = net.servo
    entry = []
    tags = []
    pairs = []
    for i, (_, _, lengths, _) in enumerate(groups):
        key = torch.eye(nr)[len(tags) : len(tags) + len(lengths), perm]
        entry.append(key[0])
        pairs.append(torch.cat([key[1:], key[-1:]], 0))
        pause = lengths >= 3
        mark = int(lengths[:-1].argmax()) if i == 0 else -1
        for j in range(len(lengths)):
            last = j == len(lengths) - 1
            tags.append([float(pause[j] or last), float(j == mark), float(last)])
    # Least squares with shuffled orthogonal keys.
    cursor.next.weight.copy_(torch.cat(pairs)[perm].T)
    cursor.tags.weight.copy_(torch.tensor(tags)[perm].T)
    cursor.start.weight.copy_(torch.stack(entry)[[0, 1, 2, 2, 2, 3, 3, 3, 4, 5]].T)
    # Supervised absolute commands, including visual counterexamples.
    q = torch.randn(4096, 6)
    target = torch.randn_like(q)
    z = torch.cat([target, q, torch.ones(len(q), 1)], 1)
    prob = torch.rand(len(q), 2).softmax(1)
    empty = q.clone()
    empty[:, 5] = 0.85
    examples = prob[:, :1] * target + prob[:, 1:] * empty
    features = (prob[:, :, None] * z[:, None, :]).flatten(1)
    estimate = torch.linalg.lstsq(features.double(), examples.double()).solution
    net.decoder.joints.weight.copy_(estimate.T.reshape(6, 2, 13))


def handling(net, groups):
    # Distinct hand poses at the boundaries of motion demonstrations.
    last = [g[-1][:, -1].transpose(1, 2).flatten(0, 1) for g in groups]
    held = torch.cat(last[1:3])
    held[:, 5] = 0.3
    lost = held.clone()
    lost[:, 5] = -0.06
    lost = torch.cat([lost, lost.clone()])
    lost[len(held) :, 5] = 0.09
    examples = [
        torch.randn(2048, 6) * 0.8,
        last[0].repeat(20, 1),
        held,
        lost,
        torch.cat(last[4:]).repeat(8, 1),
    ]
    samples = torch.cat(examples)
    flags = torch.ones(len(samples), 1)
    flags[: len(examples[0])] = 0
    data = torch.cat(
        [samples + (torch.randn_like(samples) * 0.027).clamp(-0.065, 0.065), flags], 1
    )
    y = torch.arange(5).repeat_interleave(torch.tensor(list(map(len, examples))))
    fit(net.select, data, y[:, None], [5], steps=700, lr=0.014)


def progress(net):
    # Train motion attention with nominal responses, blocked drives and
    # fast/slow contacts. Fit only the decision to request another pose.
    actor = net.servo
    x = torch.rand(40000, 6)
    x[:, 0] = torch.randint(2, (len(x),)).float()
    x[:, 1:4] = torch.where(
        torch.rand(len(x), 3) < 0.53,
        x[:, 1:4] * torch.tensor([0.005, 0.001, 0.005]),
        x[:, 1:4] ** 2 * torch.tensor([0.22, 0.16, 0.9]),
    )
    x[:, 4:] = x[:, 4:] * 1.9 - 0.17
    x[:, 5] = torch.where(torch.rand(len(x)) < 0.5, torch.tensor(-0.175), x[:, 5])
    accurate = (x[:, 1] < 0.0035) & (x[:, 2] < 0.00055) & (x[:, 3] < 0.0022)
    y = torch.where(x[:, 0].bool(), accurate, x[:, 1] < 0.115).long()
    opt = torch.optim.AdamW(
        [p for p in actor.parameters() if p.requires_grad], lr=0.005
    )
    with torch.no_grad():
        actor.observe.weight.mul_(torch.tensor([3, 18, 1500, 400, 0.02, 0.02]))
    # Units chosen for activation scaling in training and folded into weights.
    scale = torch.tensor([3, 18, 1500, 400, 0.02, 0.02])
    with torch.no_grad():
        actor.observe.weight.div_(scale)
    xx = x * scale
    for i in range(1200):
        ids = torch.randint(36000, (256,))
        loss = F.cross_entropy(actor.motion(xx[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i + 1) % 200 == 0:
            with torch.no_grad():
                logits = actor.motion(xx[36000:])
                acc = float((logits.argmax(1) == y[36000:]).float().mean())
                print("motion classification", i + 1, acc)
                if acc > 0.985:
                    break
    with torch.no_grad():
        actor.observe.weight.mul_(scale)


def train():
    prepare()
    t = load(SOURCE).act
    groups = list(extract(t))
    net = SensorACT(
        sum(len(x[2]) for x in groups), sum(len(x[1]) for x in groups), multiscale=False
    )
    transfer(net, t, groups)
    handling(net, groups)
    progress(net)
    torch.save(net.state_dict(), OUT / "motor.pt")
    print("motor saved", net.servo.next.in_features, net.decoder.factor.out_features)


if __name__ == "__main__":
    train()
