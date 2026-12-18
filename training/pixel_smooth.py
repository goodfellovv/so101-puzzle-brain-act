"""Ablate temporal integration of visual feedback on the delivery segment only."""

import mujoco
import numpy as np
import torch

from brain_act.pixel import EMPTY, PUT, TURN, Target, load, tensor
from evaluate import schedule
from expert.expert import get_state, set_state
from pixel_layout import layout
from pixel_render import PixelSim
from task import Goal, score


@torch.no_grad()
def probe():
    s = PixelSim()
    policy = load("checkpoints/pixel-v3.pt")
    b = policy.brain
    b.board.load_state_dict(torch.load("checkpoints/pixel-board.pt", weights_only=True))
    m = policy.act
    m.smoothing = torch.nn.Embedding(60, 1)
    m.smoothing.weight.zero_()
    m.smoothing.weight[PUT:EMPTY] = 0.93
    seed, fruits = schedule(True)
    ok = 0
    try:
        for i in [0, 1]:
            log = np.load(f"outputs/pixel/v3dev{i}.npz")
            q, latent, goals = log["qpos"], log["latent"], log["goal"]
            layout(s, seed, i, fruits[i])
            k = 0
            actions = log["action"]
            for j in np.flatnonzero(np.diff(latent[:, 0])) + 1:
                code = int(latent[j, 0])
                if code >= EMPTY or code < PUT:
                    continue
                while k < j:
                    s.step(actions[k], render=False)
                    k += 1
                np.testing.assert_array_equal(s.data.qpos, q[j])
                init = get_state(s)
                m.reset()
                m.token = int(latent[j - 1, 0])
                m.age = int(latent[j - 1, 1])
                m.prev = (m.token - TURN) % 3
                m.family = 3 + m.prev
                target = Target(*map(int, goals[j]))
                for _ in range(156):
                    wrist = tensor(s.frames(["wrist"])["wrist"])
                    u = m(
                        wrist,
                        torch.tensor(s.data.qpos[:6], dtype=torch.float32),
                        target,
                    )
                    s.step(u[0].numpy(), render=False)
                cell = target.cell
                goal = Goal(target.cube, target.face, 0.0, cell)
                result = score(s, goal)
                match = b.board(tensor(s.frames(["top"])["top"]), target.face)
                print(
                    i,
                    j,
                    result["success"],
                    round(result["center_error_mm"], 2),
                    round(result["yaw_error_deg"], 2),
                    round(float(match[cell]), 3),
                    flush=True,
                )
                ok += int(result["success"])
                set_state(s, init)
        print("placements", ok, "/8")
        if ok >= 7:
            torch.save(
                {"order": True, "brain": b.state_dict(), "act": m.state_dict()},
                "checkpoints/pixel-v4.pt",
            )
        val = np.load("outputs/pixel/v3dev0.npz")["qpos"]
        s.data.qpos[:] = val[2300]
        mujoco.mj_forward(s.model, s.data)
        print(
            "P12 score on dev0 third",
            float(b.board(tensor(s.frames(["top"])["top"]), 1)[2]),
        )
    finally:
        s.close()


if __name__ == "__main__":
    probe()
