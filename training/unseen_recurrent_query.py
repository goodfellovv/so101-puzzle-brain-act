"""U251/U252. Supervised recurrent attention with irregular actuator responses.

A query is a learned output bin. The network gets neither a clock nor an item
number. Only the offline training loss sees the alignment of the examples.
"""

import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import hard
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_carry_contacts import Replay
from training.unseen_feedback_data import SHA
from training.unseen_grip_data import DATA, MODELS
from training.unseen_press import measure, place
from training.unseen_safe_projection import MODEL
from training.unseen_texture import read
from training.unseen_two_sides import END, START, example

PATH = MODELS / "u251.pt"
NEW = MODELS / "u253.pt"


class MotionQuery(nn.Module):
    """Attention over a joint proposal, recurrently conditioned on sensor feedback."""

    def __init__(self, width=48, size=300, two_scale=False):
        super().__init__()
        self.two_scale = two_scale
        self.sensor = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 2))
        self.embedding = nn.Linear(size, width, bias=False)
        self.project = nn.Linear(2 * (width + 1), size, bias=False)

    def initial(self, n):
        return self.project.weight.new_zeros(n, self.embedding.out_features + 12)

    def scores(self, h, last, target, q):
        move = (q - last).abs()
        delta = torch.cat([move, move * 10 if self.two_scale else (q - target).abs()], 1)
        signal = self.sensor(torch.log1p(1000 * delta))
        context = F.pad(h, (0, 1), value=1.0)
        key = signal.softmax(1).unsqueeze(2) * context.unsqueeze(1)
        return self.project(key.flatten(1)), signal

    def forward(self, chunk, q, state):
        h, last, target = state.split([self.embedding.out_features, 6, 6], dim=1)
        scores, _ = self.scores(h, last, target, q)
        query = hard(scores)
        raw = (query[:, None] @ chunk).squeeze(1)
        return raw, torch.cat([self.embedding(query), q, raw], 1)


class CorrectiveReadout(nn.Module):
    def __init__(self, two_scale=False):
        super().__init__()
        self.propose = nn.Sequential(nn.Linear(2, 96), nn.Tanh())
        self.decode = nn.Linear(4 * 96, 300 * 6, bias=False)
        self.reader = MotionQuery(two_scale=two_scale)

    def chunk(self, cell, site):
        key = cell[:, :, None] * self.propose(site)[:, None, :]
        return self.decode(key.flatten(1)).reshape(len(key), 300, 6)

    def forward(self, cell, site, q, state):
        return self.reader(self.chunk(cell, site), q, state)


def install(net):
    assert checksum(MODEL) == SHA
    with np.load(MODEL) as f, torch.no_grad():
        net.propose[0].weight.copy_(torch.from_numpy(f["w"].T))
        net.propose[0].bias.copy_(torch.from_numpy(f["b"]))
        net.decode.weight.copy_(torch.from_numpy(f["heads"].reshape(-1, 1800).T))
    return net


def sequences(split):
    with np.load(DATA / f"u251-{split}.npz") as f:
        return torch.from_numpy(f["q"]), torch.from_numpy(f["targets"])


def examples(split):
    q, target = sequences(split)
    n, m, _ = target.shape
    last = F.pad(q[:, :-1], (0, 0, 1, 0))
    u = F.pad(target, (0, 0, 1, 0))
    current = q
    # Label delays only on actual, moving samples. Insert a repeat of the
    # last observation as if an actuator update had not arrived.
    moved = (q[:, :-1] - q[:, 1:]).abs().amax(2) > 0.003
    delayed = F.pad(moved, (1, 0))
    context = torch.arange(m + 1)[None].expand(n, -1)
    ids = torch.arange(m + 1).clamp_max(m - 1)[None].expand(n, -1)
    regular = (
        context.flatten(),
        last.flatten(0, 1),
        u.flatten(0, 1),
        current.flatten(0, 1),
        ids.flatten(),
    )
    blocked = (
        context[delayed],
        last[delayed],
        u[delayed],
        last[delayed],
        context[delayed] - 1,
    )
    return regular, blocked


def batch(net, rows):
    ix, last, u, q, y = rows
    keys = F.pad(net.embedding.weight.T, (0, 0, 1, 0))
    return *net.scores(keys[ix], last, u, q), y


@torch.no_grad()
def replay_sequences(net):
    q, target = sequences("dev")
    state = net.initial(len(q))
    ok = torch.ones(len(q), dtype=torch.bool)
    for i in range(360):
        raw, state = net(target, q[:, min(i, q.size(1) - 1)], state)
        good = target[:, min(i, target.size(1) - 1)]
        ok &= (raw == good).all(1)
    return int(ok.sum())


def train(two_scale=False):
    path = NEW if two_scale else PATH
    prepare()
    assert not path.exists()
    torch.manual_seed(816442)
    model = MotionQuery(two_scale=two_scale)
    fit = examples("fit")
    dev = examples("dev")
    print(
        "examples", [[len(ds[0]) for ds in group] for group in (fit, dev)], flush=True
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.011)
    best, last = 10**8, 0
    for step in range(1, 1201):
        inputs = []
        for kind, ds in enumerate(fit):
            idx = torch.randint(len(ds[0]), (256,))
            if kind == 0:
                idx[:12] = torch.randint(48, (12,)) * 301
            inputs.append([a[idx] for a in ds])
        out, sensor, y = batch(model, [torch.cat(z) for z in zip(*inputs, strict=True)])
        labels = torch.arange(2).repeat_interleave(256)
        loss = F.cross_entropy(out, y) + 0.4 * F.cross_entropy(sensor, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25:
            continue
        with torch.no_grad():
            miss = []
            for ds in dev:
                logits, _, expected = batch(model, ds)
                miss.append(int((logits.argmax(1) != expected).sum()))
            enough = miss[0] <= 0.001 * len(dev[0][0]) and miss[1] <= 0.02 * len(
                dev[1][0]
            )
            continuous = replay_sequences(model) if enough else -1
            print(step, "mistakes", miss, "continuous", continuous, flush=True)
            if continuous == 16 and enough:
                module = install(CorrectiveReadout(two_scale))
                module.reader.load_state_dict(model.state_dict())
                torch.save(module.state_dict(), path)
                print("selected", step, checksum(path), "passed True", flush=True)
                return
            cost = sum(miss)
            if cost < best:
                best, last = cost, step
            if step - last >= 250:
                break
    print("passed False", flush=True)


def trial(env, net, i):
    c, site, p, face, yaws = example(7658423, i)
    place(env, p, face, yaws, START)
    cell = torch.eye(4)[c : c + 1]
    destination = torch.tensor(site, dtype=torch.float32)[None]
    state = net.reader.initial(1)
    rng = np.random.default_rng([7658423, i, 57])
    start = int(rng.integers(10, 44))
    count = int(rng.integers(2, 6)) if i % 2 else 0
    observed = []
    for t in range(360):
        q = torch.tensor(env.data.qpos[:6], dtype=torch.float32)[None]
        raw, state = net(cell, destination, q, state)
        cmd = raw[0].numpy().astype(float)
        observed.append(cmd)
        # Fault injection in the test link; no indication to the policy.
        if not start <= t < start + count:
            env.step(
                np.clip(cmd, *env.model.actuator_ctrlrange.T),
                render=False,
                telemetry=False,
            )
    status, _ = measure(env, site, face)
    clear = (
        np.abs(env.data.qpos[:6] - END).max() < 0.02
        and env.data.site("gripperframe").xpos[2] >= 0.09
    )
    repeat = count > 0 and all(
        np.array_equal(v, observed[start])
        for v in observed[start + 1 : start + count + 1]
    )
    return [
        int(status.all() and clear),
        int(not np.delete(status, c).all()),
        int(clear),
        int(repeat),
    ]


@torch.inference_mode()
def validate(two_scale=False):
    prepare()
    net = CorrectiveReadout(two_scale).eval()
    net.load_state_dict(read(NEW if two_scale else PATH))
    env = Replay()
    results = []
    try:
        for i in range(64):
            results.append(trial(env, net, i))
            if (i + 1) % 8 == 0:
                print(i + 1, np.sum(results, axis=0), flush=True)
    finally:
        env.close()
    out = np.asarray(results)
    np.save(DATA / "u252.npy", out)
    won, harm, home, repeats = out.sum(0)
    print("nominal", out[::2].sum(0), "faults", out[1::2].sum(0), flush=True)
    print(
        "passed",
        bool(won >= 55 and harm <= 1 and home >= 62 and repeats >= 28),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--two-scale", action="store_true")
    args = p.parse_args()
    (validate if args.test else train)(args.two_scale)
