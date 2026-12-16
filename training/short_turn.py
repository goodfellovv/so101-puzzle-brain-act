"""Refit the regrasp ACT readout offline with shorter motion phases."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.skill_act import BLOCK, SkillACT
from training.train_turn import resize

# Lengths after train_turn.compact and train_brain.compact.
ORIGINAL = [22, 3, 26, 4, 33, 4, 21, 4, 22, 12, 9, 22, 6, 28, 16, 4, 14, 19, 19, 23, 5]
SHORT = [18, 3, 22, 4, 26, 4, 18, 4, 19, 11, 8, 18, 6, 24, 14, 4, 12, 16, 16, 19, 5]


@torch.inference_mode()
def run():
    bundle = torch.load("checkpoints/VLA3R.pt", mmap=True, weights_only=True)
    state = bundle["model"]
    net = SkillACT(1).double().eval()
    net.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("turn.")})
    assert sum(ORIGINAL) == net.length
    goals = torch.cartesian_prod(torch.tensor([0, 1, 2, 16, 17, 18]), torch.arange(3))
    z = net.decode(goals).flatten(0, 1)
    w = net.control.weight
    horizon = BLOCK * net.steps
    raw = (z @ w.transpose(0, 1).flatten(1)).reshape(len(goals), horizon, -1)
    phases = np.split(raw[:, : net.length].numpy(), np.cumsum(ORIGINAL)[:-1], axis=1)
    short = np.concatenate(
        [resize(p, n) for p, n in zip(phases, SHORT, strict=True)], axis=1
    )
    y = F.pad(torch.from_numpy(short), (0, 0, 0, horizon - sum(SHORT))).reshape(
        len(z), -1
    )
    fitted = torch.linalg.pinv(z, rtol=1e-12) @ y
    err = (z @ fitted - y).abs().max().item()
    print("steps", sum(SHORT), "max absolute readout error", err)
    if not err < 1e-8:
        raise ValueError("Inaccurate readout")
    state["turn.control.weight"] = (
        fitted.reshape(w.shape[1], w.shape[0], w.shape[2]).transpose(0, 1).contiguous()
    )
    bundle["turn_length"] = sum(SHORT)
    torch.save(bundle, "checkpoints/VLA3C.pt")


if __name__ == "__main__":
    run()
