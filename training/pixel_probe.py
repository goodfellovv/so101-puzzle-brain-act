"""Held-out manipulation trials. Diagnostics are outside the policy."""

import sys
import time

import numpy as np
import torch

from brain_act.pixel import EMPTY, PUT, REST, TURN, PixelACT, Target, tensor
from pixel_layout import layout
from pixel_render import PixelSim
from task import COMMANDS, Goal, score
from training.rollin import diagnostics
from training.train_brain import TRANSFORMS, token


@torch.inference_mode()
def probe(path="checkpoints/pixel-act.pt", count=10, stop=541):
    m = PixelACT()
    m.load_state_dict(torch.load(path, weights_only=True))
    m.eval()
    s = PixelSim()
    start = time.monotonic()
    held = turns = correct = completed = 0
    try:
        for i in range(count):
            c = i % 4
            layout(s, 916531, i, next(iter(COMMANDS)))
            m.reset()
            target = Target(c, i % 6, 0, c)
            old = None
            for k in range(stop + 1):
                wrist = tensor(s.frames(["wrist"])["wrist"])
                q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)
                prev = m.token
                a = m(wrist, q, target)
                if m.token != prev:
                    if 1 <= m.token < 4:
                        r = m.z[0] * m.norm[m.token - 1, 1] + m.norm[m.token - 1, 0]
                        guess = np.array([0.0388353, 0]) + r.item() * np.array(
                            [np.cos(m.z[1].item()), np.sin(m.z[1].item())]
                        )
                        err = (
                            np.linalg.norm(guess - s.data.body(f"cube_{c}").xpos[:2])
                            * 1000
                        )
                        print(i, "reach", k, m.token, round(err, 2), "mm")
                    elif prev < PUT:
                        d, _, rot, ok = diagnostics(s, c)
                        label = int(m.grasp.vision(wrist[:, :, ::2, ::2])[0].argmax())
                        if ok:
                            correct += int(label == token(rot))
                        print(
                            i,
                            "transition",
                            k,
                            prev,
                            m.token,
                            "held",
                            ok,
                            "orientation",
                            label,
                            token(rot) if ok else "-",
                            d.round(2),
                        )
                        if prev < TURN:
                            held += int(ok)
                        elif old is not None:
                            turns += int(
                                ok
                                and np.array_equal(
                                    rot, TRANSFORMS[(prev - TURN) % 3] @ old
                                )
                            )
                        old = rot.copy() if ok else None
                    if m.token == EMPTY:
                        break
                    if m.token == REST:
                        result = score(s, Goal(c, i % 6, 0, c))
                        completed += int(result["success"])
                        print("placed", result)
                        break
                s.step(a[0].numpy(), render=False)
            print(
                "totals",
                i + 1,
                held,
                turns,
                correct,
                completed,
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    finally:
        s.close()


if __name__ == "__main__":
    probe(sys.argv[1], *map(int, sys.argv[2:]))
