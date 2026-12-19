"""Fit recovery to ambiguous progress, visible return, and persistent non-return."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import EVENTS, initial, load, mlp, text_input
from pixel_render import PixelSim
from training.neural_core import hot
from training.neural_readout import C


def sample(n):
    decision = torch.randint(5, (n,))
    counter = torch.randint(3, (n,))
    age = torch.rand(n) * 7.3
    age[: n // 3] *= 0.30
    rest = torch.rand(n)
    hit = torch.rand(n).square()
    decision[: n // 4] = 0
    rest[: n // 4] = (rest[: n // 4] * 4).clamp_max(1)
    hit[: n // 4] *= 0.1
    x = torch.cat(
        [hot(decision, 5), hot(counter, 3), age[:, None], hit[:, None], rest[:, None]],
        1,
    )
    pending = (decision == 0) | (decision == 2) | (decision == 3)
    y = decision.clone()
    y[pending] = 0
    fail = pending & (
        ((rest > 0.89) & (age > 0.94) & (hit < 0.45))
        | (age > 6.56)
        | ((age > 5.2) & (decision != 0))
    )
    y[fail] = 2
    y[fail & (counter == 2)] = 3
    clear = ((rest - 0.89).abs() > 0.07) & ((hit - 0.45).abs() > 0.06)
    for k in (0.94, 5.2, 6.56):
        clear &= (age - k).abs() > 0.16
    return x, y, clear | ~pending


def fit():
    head = mlp(11, 48, 5)
    opt = torch.optim.AdamW(head.parameters(), lr=0.015)
    test, y, clear = sample(32768)
    strict = (y == 1) | (y == 4)
    for i in range(2400):
        x, t, _ = sample(512)
        loss = F.cross_entropy(head(x), t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 1400:
            opt.param_groups[0]["lr"] = 0.2 * 0.015
        if i % 400 == 399:
            with torch.no_grad():
                good = head(test).argmax(1) == y
                print(
                    i + 1,
                    int(good[strict].sum()),
                    int(strict.sum()),
                    float(good[clear].float().mean()),
                    flush=True,
                )
                if good[strict].all() and good[clear].float().mean() >= 0.995:
                    return head
    raise RuntimeError("recovery validation failed")


@torch.inference_mode()
def validate(m):
    s = PixelSim()
    try:
        log = np.load("outputs/neural/dev-n48/dev6.npz")
        command = text_input(str(log["command"]))
        h = initial()[0]
        s.reset("scatter_0")
        for i, q in enumerate(log["qpos"][2570:2826]):
            s.data.qpos[:] = q
            mujoco.mj_forward(s.model, s.data)
            x = (
                torch.from_numpy(s.frames(["top"])["top"])
                .permute(2, 0, 1)[None]
                .float()
                / 255
            )
            e, g, h, _ = m(command, x, h)
            if i == 0:
                print("active goal", g[:, :4].argmax().item(), flush=True)
            assert int(g[:, :4].argmax()) == 2 and int(e) == (4 if i == 0 else 0)
        print("retained through 2825", flush=True)
        x = torch.from_numpy(log["top0"]).permute(2, 0, 1)[None].float() / 255
        h = initial()[0]
        events = []
        for i in range(900):
            e, g, h, _ = m(command, x, h)
            if int(e):
                events.append((i, EVENTS[int(e)], int(g[:, :4].argmax())))
                if len(events) == 4:
                    break
        print(events, flush=True)
        assert [e[1] for e in events] == ["start", "retry", "retry", "skip"]
        assert events[0][2] == events[1][2] == events[2][2] != events[3][2]
    finally:
        s.close()


if __name__ == "__main__":
    torch.manual_seed(456823)
    torch.backends.nnpack.set_flags(False)
    net = load(C + "protected.pt")
    net.brain.respond = fit().eval()
    validate(net.brain)
    torch.save(net.state_dict(), C + "patient.pt")
