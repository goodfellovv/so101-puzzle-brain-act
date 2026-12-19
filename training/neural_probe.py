"""Development only, diagnostics after the motor prediction never reach the policy."""

import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import NeuralACT
from pixel_layout import layout
from pixel_render import PixelSim
from task import COMMANDS, Goal, score
from training.neural_readout import C
from training.rollin import diagnostics
from training.train_brain import TRANSFORMS, token


def assemble():
    from training.neural_strategy import preference

    net = NeuralACT()
    preference(net.strategy)
    for module, file in [
        (net.attention, "tokens"),
        (net.contact, "contact"),
        (net.readout, "readout"),
        (net.wrist, "wrist"),
        (net.core, "core"),
        (net.decoder, "actions"),
    ]:
        module.load_state_dict(torch.load(C + file + ".pt", weights_only=True))
    return net.eval()


def image(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255


def target(c, f):
    return torch.cat(
        [F.one_hot(torch.tensor([n]), k) for n, k in [(c, 4), (f, 6), (0, 4), (c, 4)]],
        -1,
    ).float()


@torch.inference_mode()
def run(count=10, limit=514, offset=0):
    m = assemble()
    env = PixelSim()
    start = time.monotonic()
    picked = turned = placed = 0
    try:
        for i in range(offset, offset + count):
            layout(env, 916531, i, next(iter(COMMANDS)))
            hidden = (
                torch.zeros(1, 60),
                torch.zeros(1, 288),
                torch.zeros(1, 6),
                torch.zeros(1, 3, 240, 320),
                torch.zeros(1, 6),
            )
            c = i % 4
            goal = target(c, i % 6)
            prev = -1
            old = None
            for k in range(limit):
                frame = image(env.frames(["wrist"])["wrist"])
                q = torch.tensor(env.data.qpos[:6], dtype=torch.float32)[None]
                a, h = m(frame, q, goal, hidden)
                key = int(h[0].argmax())
                if k in (0, 40, 80, 120, 225, 270, 340, 500):
                    if k == 0:
                        first = frame
                    diff = (a - m(first, q, goal, hidden)[0]).abs().max()
                    print(
                        "audit",
                        i,
                        k,
                        key,
                        "q5",
                        round(float(q[0, 5]), 3),
                        "image",
                        m.wrist(frame[:, :, ::2, ::2]).softmax(-1).numpy().round(3),
                        "change",
                        round(float(diff), 6),
                        flush=True,
                    )
                if key != prev:
                    print(
                        "code", i, k, key, "hidden", h[2].numpy().round(4), flush=True
                    )
                    if 1 <= prev < 22:
                        d, _, rot, ok = diagnostics(env, c)
                        label = int(m.contact.vision(frame[:, :, ::2, ::2])[0].argmax())
                        print(
                            "hold", k, ok, d.round(2), label, token(rot) if ok else "-"
                        )
                        if prev < 4:
                            picked += int(ok)
                        elif old is not None and k <= 514:
                            turned += int(
                                ok
                                and np.array_equal(
                                    rot, TRANSFORMS[(prev - 4) % 3] @ old
                                )
                            )
                        old = rot.copy() if ok else None
                    if key == 59:
                        result = score(env, Goal(c, i % 6, 0, c))
                        placed += int(result["success"])
                        print("placed", result)
                        break
                    if key == 58:
                        break
                prev = key
                hidden = h
                env.step(
                    a[0].numpy().clip(*env.model.actuator_ctrlrange.T), render=False
                )
            print(
                "totals",
                i + 1,
                picked,
                turned,
                placed,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    run(*map(int, sys.argv[1:]))
