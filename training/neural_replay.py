"""Replay only the brain on complete RGB prefixes of the development logs."""

import mujoco
import numpy as np
import torch

from brain_act.neural import EVENTS, Brain, initial, text_input
from pixel_render import PixelSim
from training.neural_readout import C


@torch.inference_mode()
def run():
    torch.backends.nnpack.set_flags(False)
    m = Brain()
    m.load_state_dict(
        {
            k[6:]: v
            for k, v in torch.load(
                C + "feedback.pt", weights_only=True, mmap=True
            ).items()
            if k.startswith("brain.")
        }
    )
    s = PixelSim()
    try:
        for i in [0, 1]:
            with np.load(f"outputs/neural/dev-n13/dev{i}.npz") as z:
                cmd = text_input(str(z["command"]))
                q = z["qpos"]
                previous = z["event"]
                goals = z["goal"]
            h = initial()[0]
            s.reset("scatter_0")
            for k, old in enumerate(previous):
                s.data.qpos[:] = q[k]
                mujoco.mj_forward(s.model, s.data)
                top = (
                    torch.from_numpy(s.frames(["top"])["top"])
                    .permute(2, 0, 1)[None]
                    .float()
                    / 255
                )
                event, target, h, _ = m(cmd, top, h)
                if old or event.item():
                    print(
                        "dev",
                        i,
                        k,
                        "before",
                        EVENTS[old],
                        "after",
                        EVENTS[event.item()],
                        int(target[:, :4].argmax()),
                        flush=True,
                    )
                if int(event) != int(old):
                    assert i == 1 and k in range(2940, 3046) and event.item() == 2
                    return
                if k < len(goals):
                    assert int(target[:, :4].argmax()) == goals[k, 0]
        raise RuntimeError("no earlier retry")
    finally:
        s.close()


if __name__ == "__main__":
    run()
