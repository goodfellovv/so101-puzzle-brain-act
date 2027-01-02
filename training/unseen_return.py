"""U218–219. Current and initial overhead RGB patches as the only evidence for return."""

from argparse import ArgumentParser

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.closed import Opportunity, PairedRest
from evaluate import checksum
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.closed_pairs import render
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_approach import RECORD
from training.unseen_grip_data import DATA, MODELS
from training.unseen_start import configure
from training.unseen_texture import read

TRAIN = 4718535
DEV = 6217145
TEST = 8613416
DATASET = DATA / "u218.npy"
FITTED = MODELS / "u218.pt"


def measurement():
    source = np.load(RECORD, mmap_mode="r")
    poses = source[:, 7:13]
    home = poses[0].copy()
    home[5] = 0.32
    distance = np.abs(poses[:, :5] - home[:5]).max(axis=1)
    return poses, home, distance


def scenes(seed, n, training):
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        for i in range(n):
            if i % 48 == 0:
                env.register(0, seed + i)
            rng = np.random.default_rng([seed, i, 875])
            configure(env, rig, i, training or i < 48, seed=seed)
            ref = render(env)
            pos, top, yaw = sample(seed, i + 10000)
            set_cubes(env, pos, top, yaw)
            for name in CUBES:
                env.data.joint(name + "_free").qpos[2] = 0.01994
            yield env, ref, rng
    finally:
        env.close()


def generate():
    assert not DATASET.exists()
    poses, home, distance = measurement()
    moving = poses[distance > 0.25]
    near = poses[(distance > 0.08) & (distance <= 0.25)]
    rows = []
    for seed, n in ((TRAIN, 768), (DEV, 192)):
        for i, (env, ref, rng) in enumerate(scenes(seed, n, True)):
            rest = home + rng.normal(0, 0.001, 6)
            rest[5] = rng.uniform(0.29, 0.35)
            env.data.qpos[:6] = rest
            same = render(env)
            group = near if i % 4 == 0 else moving
            env.data.qpos[:6] = group[rng.integers(len(group))]
            other = render(env)
            rows.append(np.stack([ref, same, other]))
            if (i + 1) % 96 == 0:
                print(seed, i + 1, flush=True)
    pixels = np.stack(rows)
    assert pixels.shape == (960, 3, 60, 24, 3)
    np.save(DATASET, pixels)
    print(checksum(DATASET), flush=True)


def base(module, kind):
    prefix = "brain." + kind + "."
    state = read(MODELS / "u205-package.pt")["core"]["base"]
    module.load_state_dict(
        {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
    )
    return module.eval()


def pairs():
    shifted = np.load(DATASET, mmap_mode="c")
    old = np.load("data/closed/pairs.npy", mmap_mode="c")
    ref, same, other = torch.from_numpy(shifted).unbind(1)
    live = torch.stack(
        [ref.repeat_interleave(2, dim=0), torch.stack([same, other], 1).flatten(0, 1)],
        1,
    )

    def data(images):
        first, second = images.permute(1, 0, 4, 2, 3)
        return first, second, torch.arange(len(images)) % 2

    return data(torch.from_numpy(old)), data(live)


@torch.no_grad()
def score(net, ds):
    ref, current, labels = ds
    output = torch.cat(
        [
            net(c.float() / 255, r.float() / 255)
            for r, c in zip(ref.split(32), current.split(32), strict=True)
        ]
    ).argmax(1)
    accept = output == 0
    return int(accept[labels == 0].sum()), int(accept[labels == 1].sum())


def split(ds, index):
    return [t[:index] for t in ds], [t[index:] for t in ds]


def train():
    assert not FITTED.exists()
    torch.manual_seed(514370)
    net = base(PairedRest(), "idle")
    old, new = pairs()
    known, known_test = split(old, 1536)
    novel, novel_test = split(new, 1536)
    before = score(net, novel_test)
    print("before", score(net, known_test), before, flush=True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    for step in range(1, 451):
        net.train()
        if step <= 20:
            j = torch.randint(1536, (128,))
            x, y, label = [v[j] for v in known]
        else:
            a, b = torch.randint(1536, (48,)), torch.randint(1536, (80,))
            x, y, label = [
                torch.cat([k[a], v[b]]) for k, v in zip(known, novel, strict=True)
            ]
        loss = F.cross_entropy(net(y.float() / 255, x.float() / 255), label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == 450:
            net.eval()
            k = score(net, known_test)
            v = score(net, novel_test)
            print(step, k, v, flush=True)
            if (
                k[0] >= 253
                and k[1] <= 2
                and v[0] >= 189
                and v[1] <= 2
                and 2 * (192 - v[0]) <= 192 - before[0]
                and v[0] > before[0]
            ):
                torch.save(net.state_dict(), FITTED)
                print("selected", step, checksum(FITTED), "passed True", flush=True)
                return
    print("passed False", flush=True)


def movements(i, rng):
    poses, home, distance = measurement()
    candidates = np.flatnonzero((distance[:-1] >= 0.01) & (distance[1:] < 0.01)) + 1
    candidates = candidates[
        (candidates > 4550) & (np.abs(poses[candidates, 5] - 0.32) < 0.03)
    ]
    k = candidates[i % len(candidates)]
    end = poses[k - 23 : k + 1]
    away = poses[distance > 0.25]
    states = np.vstack(
        [poses[699:714], away[rng.integers(len(away), size=10)], end, home]
    )
    error = np.abs(states[:, :5] - home[:5]).max(axis=1)
    earliest = int(np.flatnonzero(error > 0.05)[-1] + 1)
    return states, earliest


def write_time(head, net, patches):
    data = torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255
    score = net(data[1:], data[:1].expand(len(data) - 1, -1, -1, -1)).softmax(1)[:, :1]
    timeline = torch.cat([score, score[-1:].expand(18, -1)])
    gate = torch.cat([timeline, torch.ones_like(timeline)], 1)
    logits, _ = head(gate[None], torch.zeros(1, 16))
    selected = logits[0].argmax(1).nonzero().flatten()
    return int(selected[0]) if len(selected) else -1


@torch.inference_mode()
def validate(model=FITTED, output=DATA / "u219.npz", network=PairedRest):
    head = base(Opportunity(), "opportunity")
    nets = [base(PairedRest(), "idle"), network().eval()]
    nets[1].load_state_dict(read(model))
    dest = output
    assert not dest.exists()
    rows = []
    for i, (env, ref, rng) in enumerate(scenes(TEST, 64, False)):
        poses, first = movements(i, rng)
        frames = [ref]
        for q in poses:
            env.data.qpos[:6] = q
            frames.append(render(env))
        times = [write_time(head, m, np.stack(frames)) for m in nets]
        rows.append([first, *times])
        if (i + 1) % 8 == 0:
            print(i + 1, rows[-1], flush=True)
    data = np.array(rows)
    np.savez(dest, values=data)
    passed = True
    for name, batch in (("varied", data[:48]), ("nominal", data[48:])):
        times = batch[:, 1:]
        earlier = (times >= 0) & (times < batch[:, :1])
        true = (times >= batch[:, :1]).sum(0)
        missed = (times < 0).sum(0)
        print(
            name,
            "valid",
            true,
            "premature",
            earlier.sum(0),
            "missed",
            missed,
            flush=True,
        )
        passed &= not earlier[:, 1].any() and true[1] >= true[0]
        if name == "varied":
            passed &= true[1] >= 46 and missed[1] < missed[0]
    print("passed", bool(passed), flush=True)


if __name__ == "__main__":
    prepare()
    p = ArgumentParser()
    p.add_argument("step", choices=("render", "train", "test"))
    {"render": generate, "train": train, "test": validate}[p.parse_args().step]()
