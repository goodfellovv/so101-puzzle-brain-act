"""Re-estimate local change with occlusion uncertainty and matched static pairs."""

import mujoco
import numpy as np
import torch
from torch.nn import functional as F

from brain_act.pixel import load, tensor
from pixel_render import PixelSim
from training.pixel_data import ROOT


def train(m):
    raw = (
        torch.tensor(np.load(ROOT / "hand.npz")["rgb"][:840])
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    x = F.interpolate(raw[:, :, 7:67, 57:117], (12, 12), mode="bilinear")
    read = m.board.motion
    opt = torch.optim.AdamW(read.parameters(), lr=0.004)
    for i in range(240):
        ref = x[torch.randint(len(x), (128,))]
        same = ref + torch.randn_like(ref) * torch.rand(128, 1, 1, 1) * 0.025
        same[:32] = ref[:32]
        changed = ref.roll(2, 0)
        changed[:64] = torch.tensor([0.84, 0.76, 0.64])[None, :, None, None]
        # Include low-contrast changes, in particular near the workspace border.
        mag = torch.rand(128, 1, 1, 1) * 0.85 + 0.15
        changed = ref + mag * (changed - ref)
        occluded = torch.where(
            torch.arange(12)[None, None, None, :]
            < torch.randint(4, 13, (128, 1, 1, 1)),
            torch.rand_like(ref) * 0.1,
            ref,
        )
        pairs = torch.cat([(ref - y).abs() for y in [same, changed, occluded]])
        labels = torch.tensor([0.0, 1.0, 0.55]).repeat_interleave(128)
        logits = read(pairs.flatten(1) * 3)
        loss = F.binary_cross_entropy_with_logits(logits[:, 1] - logits[:, 0], labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("zero signal", float(read(torch.zeros(432)).softmax(-1)[1].detach()))


@torch.no_grad()
def replay(b):
    log = np.load("outputs/pixel/v5dev1.npz")
    s = PixelSim()
    try:
        # Only the stalled fourth attempt, without reusing the motor state.
        b.reset()
        s.reset("scatter_0")
        q = log["qpos"]
        events = []
        for i in range(2555, 2851, 5):
            s.data.qpos[:] = q[i]
            mujoco.mj_forward(s.model, s.data)
            event, goal = b(str(log["command"]), tensor(s.frames(["top"])["top"]))
            if event != "continue":
                events.append((i, event, goal))
        print("fourth approach", events, "progress", b.progress)
        return len(events) == 1 and events[0][2].cube == 3
    finally:
        s.close()


def main():
    torch.manual_seed(32830)
    p = load("checkpoints/pixel-v5.pt")
    p.brain.attention.temperature = 8.0
    train(p.brain)
    if not replay(p.brain):
        raise RuntimeError("interrupted a moving cube")
    state = torch.load("checkpoints/pixel-v5.pt", weights_only=True)
    state.update(top_temperature=8.0, brain=p.brain.state_dict())
    torch.save(state, "checkpoints/pixel-v6.pt")


if __name__ == "__main__":
    main()
