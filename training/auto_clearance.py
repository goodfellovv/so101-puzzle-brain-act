"""Offline physical search for collision-free approaches. No test traces are read."""

import mujoco
import numpy as np
import torch

from brain_act.autonomous import TurnACT
from pixel_layout import set_cubes
from sim import Sim
from training.auto_reference import OUT, angles, setup, step
from training.auto_turn import simplify, source


@torch.inference_mode()
def train():
    setup()
    roll, y = source()
    ids = simplify(y, 0.028)
    net = TurnACT(len(ids))
    net.load_state_dict(
        torch.load(OUT / "u09.pt", map_location="cpu", weights_only=True)
    )
    poses = y[:, :, ids].clone()
    opens = torch.where(poses[0, 0, :, 5] > 1)[0]
    travel = poses[0, 0, opens, :5].diff(dim=0).abs().amax(1)
    j = int(opens[1 + int(travel.argmax())])
    eye = torch.eye(len(ids))
    print("open transport query", j, flush=True)
    s = Sim(render=False, light_render=True)
    rng = np.random.default_rng(815425)
    try:
        for mode in range(3):
            trials = []
            for g in range(6):
                q = poses[3 * g + mode, g, j - 1 : j + 2]
                s.reset("scatter_0")
                s.data.qpos[:6] = q[-1].numpy()
                mujoco.mj_forward(s.model, s.data)
                pos = s.data.site("gripperframe").xpos[:2].copy() + rng.uniform(
                    -0.002, 0.002, 2
                )
                trials.append((q, pos, rng.uniform(-0.07, 0.07)))
            scores = []
            options = [0.0, -0.055, -0.105, -0.155, -0.205]
            for lift in options:
                hits = []
                for raw, pos, yaw in trials:
                    q = raw.clone()
                    q[1, 1] += lift
                    s.reset("scatter_0")
                    s.data.qpos[:6] = q[0].numpy()
                    s.data.ctrl[s._actuators] = q[0].numpy()
                    set_cubes(
                        s,
                        np.array([pos, [0.27, 0.0], [0.26, 0.1], [0.22, -0.1]]),
                        [0] * 4,
                        [yaw, 0.0, 0.0, 0.0],
                    )
                    peak = 0.0
                    moved = False
                    for k in range(65):
                        measured = angles(s)
                        act = net.motor(
                            eye[j : j + 1],
                            q[1:2],
                            measured,
                            torch.tensor([[-6.0, 6.0, -6.0]]),
                        )
                        step(s, act)
                        peak = max(
                            peak,
                            float(np.linalg.norm(s.data.body("cube_0").xpos[:2] - pos)),
                        )
                        if (measured - q[1]).abs().max() < 0.003:
                            moved = True
                            break
                    hits.append(peak * 1000 + int(not moved) * 100)
                scores.append(float(np.mean(hits)))
            best = np.argmin(np.round(scores, 3))
            poses[mode::3, :, j, 1] += options[best]
            print(
                "variant",
                mode,
                "mean displacement plus timeout",
                np.round(scores, 3),
                "selected",
                options[best],
                flush=True,
            )
        features = net.features(torch.nn.functional.pad(roll, (4, 1))).double()
        weights = torch.linalg.pinv(features, rtol=2e-5) @ poses.flatten(2).double()
        net.poses.weight.copy_(weights.permute(2, 0, 1))
        torch.save(net.state_dict(), OUT / "u10.pt")
    finally:
        s.close()


if __name__ == "__main__":
    train()
