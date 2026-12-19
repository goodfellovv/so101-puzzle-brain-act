"""Measure standalone release sensitivity using the same initial physical states."""

import numpy as np
import torch

from brain_act.neural import load
from expert.expert import get_state, set_state
from pixel_layout import layout
from pixel_render import PixelSim
from sim import FACE_NORMALS, FACE_RIGHT
from task import Goal, score, yaw_of
from training.neural_neighbors import populate
from training.neural_probe import image
from training.neural_readout import C
from training.rollin import diagnostics, step


def inputs(s, net):
    x = image(s.frames(["wrist"])["wrist"])[:, :, ::2, ::2]
    shift = net.contact.vision(x)[1]
    z = torch.zeros(1, 6)
    z[0, 0] = shift
    visual = net.wrist(x)
    q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)[None]
    return z, visual, q


def decode(args, decoder, token):
    y = []
    for j in range(10):
        y.append(
            decoder(torch.eye(64)[token : token + 1], torch.eye(18)[j : j + 1], *args)[
                0
            ]
        )
    return torch.cat(y).numpy()[:156]


def dev(s, model, new):
    report = []
    for folder in ("dev-n38", "dev-n41"):
        for i in [6, 7]:
            z = np.load(f"outputs/neural/{folder}/dev{i}.npz")
            h = z["latent"][:, 0].astype(int)
            layout(s, 4611686018427388445, i, "яблоко" if i == 6 else "виноград")
            actions = z["action"]
            p = 0
            for k in np.flatnonzero(np.diff(h, prepend=-1)):
                if not 22 <= h[k] < 58 or k + 150 >= len(h):
                    continue
                step(s, actions[p:k])
                p = k
                state = get_state(s)
                c = (h[k] - 22) // 9
                target = Goal(c, 3 if i == 6 else 5, 0, c)
                args = inputs(s, model)
                y = decode(args, new, h[k])
                base = actions[k : k + 156]
                row = []
                for a in [base, y]:
                    set_state(s, state)
                    step(s, a)
                    row.append(round(score(s, target)["center_error_mm"], 3))
                set_state(s, state)
                print(folder, i, h[k], row, flush=True)
                report.append(row)
    print("dev below 2mm", np.sum(np.array(report) < 2, axis=0), flush=True)


def train_set(s, net, new):
    success = np.zeros(3)
    jitter = np.zeros(3)
    n = 0
    src = np.load("data/hierarchy/motor2.npz")
    z = src["x"]
    beta = np.linalg.pinv(np.c_[np.ones(len(z)), z]) @ src["y"].reshape(36, len(z), -1)
    for part in (0, 8):
        f = np.load(f"data/D04{part}.npz")
        for (key, g, h), state in zip(f["meta"], f["states"], strict=True):
            if g == 9:
                continue
            c = key % 4
            last = (g if h == 9 else h) + 1
            x = torch.cat(
                [
                    torch.eye(4)[c].expand(24, -1),
                    torch.eye(24),
                    torch.eye(4)[last].expand(24, -1),
                ],
                1,
            )
            for rot in net.contact.motor(x).argmax(1).unique().tolist():
                if rot < 3:
                    continue
                code = c * 9 + last * 3 + rot - 3
                neighbors = populate(s, state, c, False)
                _, _, r, held = diagnostics(s, c)
                if not held:
                    continue
                face = int(np.argmax(FACE_NORMALS @ r[2]))
                expected = (rot - 4) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
                args = inputs(s, net)
                y = (np.array([1.0, float(args[0][0, 0])]) @ beta[code]).reshape(-1, 6)
                y[abs(y[:, 5]) < 0.001, 5] = 0.32
                for j, a in enumerate(
                    (
                        y,
                        decode(args, net.decoder, 22 + code),
                        decode(args, new, 22 + code),
                    )
                ):
                    populate(s, state, c, False)
                    jitter[j] = max(
                        jitter[j], abs(np.diff(a[94:117, :5], axis=0)).max()
                    )
                    step(s, a)
                    row = score(s, Goal(c, face, expected, c))
                    success[j] += int(
                        row["success"]
                        and all(
                            score(s, Goal(v, 0, 0, v))["success"] for v in neighbors
                        )
                    )
                n += 1
                if n % 36 == 0:
                    print(
                        "n",
                        n,
                        "labels/current/new",
                        success,
                        "jitter",
                        jitter,
                        flush=True,
                    )


@torch.inference_mode()
def run():
    torch.backends.nnpack.set_flags(False)
    m = load(C + "reposition.pt").act
    new = load(C + "precise.pt").act.decoder
    s = PixelSim()
    try:
        dev(s, m, new)
        train_set(s, m, new)
    finally:
        s.close()


if __name__ == "__main__":
    run()
