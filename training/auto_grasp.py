"""Offline compression of unlabelled action traces, followed by feedback imitation."""

import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.autonomous import GraspACT
from brain_act.floating import load
from training.auto_reference import DATA, OUT, SOURCE, setup


def knots(data):
    """Find changes of direction across demonstrations, ignoring stationary samples."""
    path = data[:, :, 6:11].transpose(1, 0, 2).reshape(data.shape[1], -1)
    step = np.diff(path, axis=0)
    lengths = np.linalg.norm(step, axis=1)
    moving = np.flatnonzero(lengths > 0.001)
    unit = step[moving] / lengths[moving, None]
    turns = (unit[1:] * unit[:-1]).sum(1)
    ids = [int(t) + 1 for t in moving[:-1][turns < 0.8] if t > 1]
    ids.append(int(moving[-1]) + 1)
    jaw = data[:, :, 11].mean(0)
    ids.extend(int(t + 1) for t in np.flatnonzero(np.diff(jaw) < -0.3) if t > 1)
    return sorted(set(ids))


@torch.no_grad()
def proposals(m, teacher, data, ids):
    """Fit an absolute pose head from sampled teacher outputs. No time input for the student."""
    head = m.poses
    head.encode.load_state_dict(teacher.decoder.encoder.state_dict())
    for name in ["adapt", "attention", "readout", "wrist"]:
        getattr(m, name).load_state_dict(getattr(teacher, name).state_dict())
    latents = torch.rand(3, 256, 3) * 2 - 1
    latents[:, :, 1] *= 1.6
    demos = []
    # Only the offline teacher consumes these query codes and offsets.
    with torch.no_grad():
        dec = teacher.decoder
        for j in range(3):
            y = []
            z = F.pad(latents[j], (0, 3))
            basis = dec.encode(z).double()
            for t in ids:
                if t < 80:
                    v = torch.tensor(data[:, t, 6:12].mean(0)).expand(len(z), -1)
                else:
                    token = torch.eye(64)[j + 1 : j + 2]
                    h = dec.expand(dec.decode(token, torch.eye(18)[[(t - 80) // 16]]))
                    w = dec.commands(h.double()).view(16, 6, 146)[(t - 80) % 16]
                    v = basis @ w[:, : basis.shape[1]].T
                y.append(v)
            demos.append(torch.stack(y, 1))
    inputs = torch.eye(3).repeat_interleave(latents.shape[1], dim=0)
    x = head.features(inputs, latents.flatten(0, 1)).double()
    expected = torch.cat(demos)
    k = head.keys().double()
    factors = torch.linalg.pinv(x, rtol=1e-8) @ expected.flatten(1)
    proj = factors.T.reshape(len(ids), -1)
    matrix = torch.linalg.pinv(k) @ proj
    head.project.bias.zero_()
    head.project.weight.copy_(matrix.T)
    z = torch.tensor(data[:, 80, 16:19]).float()
    modes = torch.eye(3)[data[:, 80, 15].astype(int) - 1]
    pred = head(modes, z)
    diff = np.abs(pred.numpy() - data[:, ids, 6:12])
    print("commands max error", diff.max(), diff.max((0, 2)), flush=True)
    assert diff.max() < 0.003


def align(m, data, ids, feedback):
    """Dwell examples from converged joints and examples with random actuator lag."""
    n = len(ids)
    net = m.track
    x = torch.tensor(data).float()
    p = x[:, ids, 6:12]
    delays = torch.tensor([min(t + 8, data.shape[1] - 1) for t in ids])
    fingers = x[:, delays, 5].mean(0)
    # The observed nadir during jaw contact differs from the actuator setpoint.
    fingers = torch.where(p[0, :, 5] < 0, x[:, -1, 5].mean(), p[0, :, 5])
    with torch.no_grad():
        net.finger.weight.copy_(fingers[None])
        net.observe.weight.mul_(torch.tensor([600.0, 55.0, 3100.0, 260.0]))
        if feedback:
            net.observe.weight.copy_(
                torch.diag(torch.tensor([900.0, 115.0, 7000.0, 700.0])).repeat(4, 1)
            )
            net.observe.bias.zero_()
            net.observe.requires_grad_(False)
    net.finger.weight.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.0001)
    # Prominence of each teacher view is estimated from stable, scene-independent poses.
    stable = (p.std(0).amax(1) < 1e-5).nonzero().flatten()
    assert len(stable) == 2
    print(
        "view queries",
        stable.tolist(),
        "aperture estimates",
        fingers.tolist(),
        flush=True,
    )
    for it in range(1150):
        batch = 384
        j = torch.randint(n + 1, (batch,))
        start = j == n
        src = torch.eye(n + 1)[j, :n]
        idx = j.clamp_max(n - 1)
        pose = p[torch.randint(len(x), (batch,)), idx]
        # Randomize lag and deviations around the held configuration.
        eps = torch.rand(batch, 4)
        settled = torch.rand(batch, 4) < 0.85
        eps = torch.where(settled, eps, 2 + eps**3 * 900)
        eps = eps * torch.tensor([0.0008, 0.006, 0.0001, 0.001])
        signs = torch.randn(batch, 12).sign()
        err = eps[:, [0, 0, 0, 0, 0, 1]] * signs[:, :6]
        delta = eps[:, [2, 2, 2, 2, 2, 3]] * signs[:, 6:]
        q = torch.cat((pose[:, :5], fingers[idx, None]), 1) + err
        done = settled.all(1) & ~start
        dest = torch.where(start, 0, idx + done.long()).clamp_max(n - 1)
        write = (idx[:, None] == stable[None]) & done[:, None]
        stop = done & (idx == n - 1)
        if feedback:
            initial = x[0, 0, :6].expand(batch, -1)
            q[start] = initial[start]
            delta[start] = 0.0
            pose[start] = initial[start]
        a, b = net(src, pose, q, q - delta)
        y = torch.cat((write, stop[:, None]), 1).float()
        loss = F.cross_entropy(a, dest) + F.binary_cross_entropy_with_logits(b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        net.align[-1].weight.mul_(4)
        net.align[-1].bias.mul_(4)
        print(
            "transition errors",
            int((a.argmax(1) != dest).sum()),
            "memory",
            int(((b > 0) != y).sum()),
            flush=True,
        )


def fit_motor(m, data, ids, feedback):
    """Fit input-dependent attention to the demonstrated motion increments."""
    head = m.motor
    n = len(ids)
    opt = torch.optim.AdamW(head.parameters(), lr=0.018, weight_decay=0.0001)
    x = torch.tensor(data).float()
    dist = []
    for j, end in enumerate(ids):
        prev = ids[j - 1] + 1 if j else 0
        speed = (x[:, prev : end + 1, 6:11] - x[:, prev : end + 1, :5]).abs().amax(2)
        dist.append(speed.quantile(0.85))
    caps = torch.stack(dist).clamp(0.004, 0.072)
    print("observed speed scales", caps.tolist(), flush=True)
    for it in range(950):
        j = torch.randint(n, (384,))
        state = torch.eye(n)[j]
        delta = torch.rand(len(j), 1) ** 3 * 2
        # Action targets from augmented examples of arm lag, with independent gripper actuation.
        f = caps[j, None]
        y = torch.cat(
            [torch.minimum(f / delta, torch.ones_like(delta)), torch.ones_like(delta)],
            1,
        )
        v = head.speed(torch.cat((state, delta), 1))
        rgb = x[
            torch.randint(len(x), (384,)), torch.randint(x.shape[1], (384,)), -3:
        ].softmax(-1)
        choice = rgb.argmax(1) == 0
        recovery = F.mse_loss(head.recovery(rgb), torch.full((384, 1), 0.85))
        appearance = F.cross_entropy(
            head.appearance(rgb), choice.long(), weight=torch.tensor([1.0, 60.0])
        )
        loss = (v.sigmoid() - y).square().mean() * 60 + appearance + recovery
        if feedback:
            loss = F.mse_loss(v, torch.logit(y, eps=0.02)) + appearance + recovery
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        head.appearance.weight.mul_(4)
        head.appearance.bias.mul_(4)
        k = torch.tensor([[0.0, 0.001, 0.01, 0.05, 0.1, 0.3, 1.0]])
        for j in range(n):
            print(
                j,
                head.speed(torch.cat([torch.eye(n)[j].expand(k.numel(), -1), k.T], 1))
                .sigmoid()[:, 0]
                .numpy()
                .round(3),
            )


def run():
    setup()
    start = time.monotonic()
    data = np.stack([np.load(DATA / f"demo{i}.npy") for i in range(8)])
    ids = knots(data)
    print("discovered", ids, flush=True)
    teacher = load(SOURCE).act
    model = GraspACT(len(ids)).eval()
    proposals(model, teacher, data, ids)
    del teacher
    feedback = "--feedback" in sys.argv
    align(model, data, ids, feedback)
    fit_motor(model, data, ids, feedback)
    torch.save(model.state_dict(), OUT / ("u04.pt" if feedback else "u03.pt"))
    print("trained s", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run()
