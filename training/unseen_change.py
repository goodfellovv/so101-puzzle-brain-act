"""Pairs for a top-view change token. Renderer state is used only for training."""

import argparse

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.change import Change
from evaluate import checksum
from pixel_layout import sample, set_cubes
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_sources import TrainingSim
from training.unseen_disappearance import painter
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read

TRAIN = (62934213, 1649223, 16, "u144-fit")
DEV = (37922418, 1073314, 8, "u144-dev")
SIZE = 96


def render(config):
    seed, first, count, label = config
    prepare()
    poses = np.load("data/closed/attention.npy", mmap_mode="r")
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        for g in range(count):
            path = DATA / f"{label}-{g:02d}.pt"
            if path.exists():
                continue
            substitute(env, 0, first + g, painter)
            rows = []
            for i in range(g * SIZE, (g + 1) * SIZE):
                rng = np.random.default_rng([seed, i, 116])
                env.bind(rng.permutation(4))
                env.reset("scatter_0")
                rig.vary(seed, i, shifted=True, train=config == TRAIN)
                set_cubes(env, *sample(seed, i))
                k = CUBES[int(rng.integers(4))]
                for name in CUBES:
                    env.data.joint(name + "_free").qpos[2] = 0.01994
                category = i % 3
                j = (
                    int(rng.integers(len(poses)))
                    if category == 2
                    else int(rng.integers(698, 752))
                )
                frames = []
                for b in range(2):
                    env.data.qpos[:6] = poses[j, 7 + 6 * b : 13 + 6 * b]
                    object_q = env.data.joint(k + "_free").qpos
                    if b and category == 0:
                        object_q[2] = -0.730
                    elif b and category == 2:
                        object_q[:2] += rng.uniform(-0.002, 0.002, 2)
                    mujoco.mj_forward(env.model, env.data)
                    rgb = torch.from_numpy(env.frames(["top"])["top"]).permute(2, 0, 1)
                    frames.append(Change.snapshot(rgb[None])[0].contiguous())
                rows.append(torch.stack(frames))
            pair = torch.stack(rows)
            codes = torch.arange(SIZE) % 3
            assert pair.dtype == torch.uint8 and pair.shape == (SIZE, 2, 3, 60, 80)
            assert codes.bincount().tolist() == [32, 32, 32]
            torch.save((pair, codes), path.with_suffix(".tmp.pt"))
            path.with_suffix(".tmp.pt").rename(path)
            print(label, g, checksum(path), flush=True)
    finally:
        env.close()


def load(config):
    _, _, n, label = config
    items = [read(DATA / f"{label}-{j:02d}.pt") for j in range(n)]
    x, c = (torch.cat(v) for v in zip(*items, strict=True))
    assert len(x) == SIZE * n and c.bincount().tolist() == [32 * n] * 3
    return x, c


@torch.no_grad()
def grade(net, pairs, labels):
    ans = torch.cat(
        [net(*x.unbind(1)).argmax(1) for x in pairs.float().div_(255).split(24)]
    )
    return [int(ans[labels == k].sum()) for k in range(3)]


def fit():
    prepare()
    torch.manual_seed(945012)
    path = MODELS / "u145.pt"
    if path.exists():
        raise FileExistsError(path)
    x, c = load(TRAIN)
    test = load(DEV)
    model = Change()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    last, best = 0, None
    for i in range(1, 601):
        idx = torch.randint(len(c), (24,))
        data = x[idx].float() / 255
        data = data + torch.randn_like(data) * torch.rand(1) * 0.007
        logits = model(*data.unbind(1))
        loss = F.cross_entropy(
            logits, (c[idx] == 0).long(), weight=torch.tensor([1.5, 1.0])
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        if i in (225, 400):
            opt.param_groups[0]["lr"] *= 0.5
        if not i % 25:
            a, b, d = grade(model, *test)
            penalty = max(0, 244 - a) + 3 * max(0, b + d - 1)
            key = penalty, b + d, 256 - a
            if best is None or key < best:
                best, last = key, i
                torch.save(model.state_dict(), path)
            print(i, "true", a, "false", b, d, "best", last, flush=True)
            if not penalty or i - last >= 175:
                break
    print("chosen", last, checksum(path), "passed", best[0] == 0, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["render", "fit"])
    if p.parse_args().task == "render":
        for conf in (TRAIN, DEV):
            render(conf)
    else:
        fit()
