"""Isolated test of the ACT on unseen, cluttered training layouts."""

import numpy as np
import torch

from brain_act.neural import initial, load
from pixel_layout import layout, sample
from pixel_render import PixelSim
from training.neural_probe import image, target
from training.neural_readout import C
from training.rollin import diagnostics


@torch.inference_mode()
def run():
    torch.backends.nnpack.set_flags(False)
    m = load(C + "strategy.pt").act
    env = PixelSim()
    seed = 7058931
    first = extra = n = 0
    try:
        for i in range(5000):
            p, _, _ = sample(seed, i)
            c = i % 4
            r = np.linalg.norm(p[c] - [0.0388353, 0])
            d = min(np.linalg.norm(q - p[c]) for j, q in enumerate(p) if j != c)
            if r < 0.146 or d > 0.075:
                continue
            layout(env, seed, i, "яблоко")
            goal = target(c, i % 6)
            memory = initial()[1][-1]
            for k in range(2):
                hidden = initial()[1][:-1] + (memory,)
                for t in range(225):
                    frame = image(env.frames(["wrist"])["wrist"])
                    q = torch.tensor(env.data.qpos[:6], dtype=torch.float32)[None]
                    raw, hidden = m(frame, q, goal, hidden)
                    env.step(
                        raw[0].numpy().clip(*env.model.actuator_ctrlrange.T),
                        render=False,
                    )
                memory = hidden[-1]
                assert int(memory[0, -2:].argmax()) == k
                held = diagnostics(env, c)[3]
                print(
                    "case",
                    n,
                    "layout",
                    i,
                    "option",
                    k,
                    "held",
                    held,
                    "roll",
                    round(float(env.data.qpos[4]), 3),
                    flush=True,
                )
                if held:
                    first += 1 - k
                    extra += k
                    break
            n += 1
            if n == 24:
                break
        print("first", first, "extra", extra, "of", n, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    run()
