"""Mount and lighting randomisation for training only. No policy dependency."""

from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from training.auto_reference import SOURCE, setup
from training.robust_data import scatter
from training.robust_fit import labels, linear

DATA = Path("data/closed")
OUT = Path("checkpoints/closed")


def prepare():
    setup()
    for path in (DATA, OUT):
        path.mkdir(parents=True, exist_ok=True)


class RandomMount(Rig):
    def __init__(self, env):
        super().__init__(env)
        self.pose = env.model.cam_pos[self.ids].copy()
        self.axes = np.zeros((2, 3, 3))
        for mat, quat in zip(self.axes, self.base, strict=True):
            mujoco.mju_quat2Mat(mat.ravel(), quat)

    def vary(self, seed, i, shifted=True, train=False):
        rng = np.random.default_rng([seed, i, 192637])
        delta = rng.uniform(-1, 1, (2, 3)) * np.array(
            [[0.002, 0.002, 0.001], [0.0006, 0.0006, 0.0003]]
        )
        if not shifted:
            delta.fill(0)
        self.env.model.cam_pos[self.ids] = (
            self.pose + (self.axes @ delta[..., None])[..., 0]
        )
        spec = sample(seed, i, scale=1.05 if train else 1.0)
        if train and i % 4 == 2:
            spec["brightness"] = rng.uniform(0.7, 1.25)
            spec["azimuth"] = rng.uniform(-40, 40)
        self.apply(spec)
        return spec, delta


@torch.no_grad()
def collect(n=3072):
    prepare()
    net = load(SOURCE)
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    rows = []
    try:
        layout(s, 839511, 0, "яблоко")
        home = s.data.qpos[:6].copy()
        for i in range(n + 512):
            train = i < n
            seed = 839511 if train else 442741
            scatter(s, seed, i)
            s.data.qpos[:6] = home
            spec, displacement = rig.vary(seed, i, i % 4 != 0, train)
            frames = s.frames(["top", "wrist"])
            tilt = np.array(spec["tilt"])
            # Equivalent principal ray on the table and near the gripper.
            tilt[:, :2] += np.rad2deg(
                displacement[:, [1, 0]] * [1, -1] / np.array([[0.58], [0.225]])
            )
            white = 1 / (spec["brightness"] * np.array(spec["tint"]))
            row = []
            for name, head in [("top", net.brain), ("wrist", net.act)]:
                x = torch.from_numpy(frames[name]).permute(2, 0, 1)[None].float() / 255
                row.extend([v[0].numpy() for v in head.adapt.features(x)])
            rows.append([*row, tilt, white, displacement])
            if (i + 1) % 512 == 0:
                print("pairs", i + 1, flush=True)
                np.savez(DATA / "mount.npz", *map(np.stack, zip(*rows, strict=True)))
    finally:
        s.close()


@torch.no_grad()
def fit(n=3072):
    prepare()
    net = load(SOURCE)
    d = np.load(DATA / "mount.npz")
    top, cw, wrist, ww, tilt, white, displacement = [d[k] for k in d.files]
    assert len(tilt) == n + 512
    for k, (name, head, x, c) in enumerate(
        (("top", net.brain, top, cw), ("wrist", net.act, wrist, ww))
    ):
        m = head.adapt
        x, c = torch.from_numpy(x), torch.from_numpy(c)
        goal = labels(tilt[n:, k], k)
        moved = np.any(displacement[n:, k] != 0, axis=-1)

        def test(m=m, x=x, c=c, goal=goal, moved=moved, name=name):
            f = m.flow(m.pose(x[n:])).numpy()
            e = np.linalg.norm(
                (f - goal).reshape(len(f), 2, -1) * np.array([160, 120])[None, :, None],
                axis=1,
            )
            color = abs(m.white(c[n:]).numpy() - white[n:]).mean()
            result = [np.percentile(e[moved], 95), np.percentile(e[~moved], 95), color]
            print(
                name,
                "shifted/standard p95 px, color mae",
                np.round(result, 6),
                flush=True,
            )
            return result

        old = {a: b.clone() for a, b in m.state_dict().items()}
        before = test()
        h = torch.nn.Linear(x.size(1), 3)
        linear(h, x[:n], tilt[:n, k] - m.pose(x[:n]).numpy(), 1.25)
        m.pose.weight.add_(h.weight)
        m.pose.bias.add_(h.bias)
        linear(m.white[2], m.white[:2](c[:n]), white[:n], 2e-6)
        after = test()
        if after[0] >= before[0] or after[1] > before[1] + 0.1:
            print("retain original pose", name)
            m.pose.load_state_dict({j: old[f"pose.{j}"] for j in ("weight", "bias")})
        if after[2] >= before[2]:
            print("retain original color", name)
            m.white[2].load_state_dict(
                {j: old[f"white.2.{j}"] for j in ("weight", "bias")}
            )
        torch.save(m.state_dict(), OUT / f"{name}.pt")


@torch.no_grad()
def shrink():
    prepare()
    net = load(SOURCE)
    m = net.act.adapt
    d = np.load(DATA / "mount.npz")
    x = torch.from_numpy(d["arr_2"][:3072])
    goal = d["arr_4"][:3072, 1]
    h = torch.nn.Linear(x.size(1), 3)
    linear(h, x, goal - m.pose(x).numpy(), 1.25)
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    rows = []
    seed = 592201
    try:
        layout(s, seed, 0, "яблоко")
        home = s.data.qpos[:6].copy()
        for i in range(512):
            scatter(s, seed, i)
            s.data.qpos[:6] = home
            spec, displacement = rig.vary(seed, i, shifted=i % 2 == 0)
            a = (
                torch.from_numpy(s.frames(["wrist"])["wrist"])
                .permute(2, 0, 1)[None]
                .float()
                / 255
            )
            tilt = np.array(spec["tilt"][1])
            tilt[:2] += np.rad2deg(displacement[1, [1, 0]] * [1, -1] / 0.225)
            rows.append((m.features(a)[0], tilt))
    finally:
        s.close()
    inputs, t = zip(*rows, strict=True)
    truth = labels(t, 1)

    def score():
        flow = m.flow(m.pose(torch.cat(inputs))).numpy()
        err = np.linalg.norm(
            (flow - truth).reshape(512, 2, -1) * np.array([160, 120])[None, :, None],
            axis=1,
        )
        return np.array([np.percentile(err[i::2], 95) for i in range(2)])

    before = score()
    m.pose.weight.add_(h.weight * 0.5)
    m.pose.bias.add_(h.bias * 0.5)
    after = score()
    print("wrist shifted/standard p95 px", before, after)
    if after[0] < before[0] * 0.8 and after[1] < before[1] + 0.1:
        torch.save(m.state_dict(), OUT / "wrist.pt")
        print("passed")


if __name__ == "__main__":
    collect()
    fit()
    shrink()
