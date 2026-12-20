"""Re-run the grasp net and freeze each resulting state for independent turn tests."""

from pathlib import Path

import numpy as np
import torch

from brain_act.autonomous import load_grasp
from expert.expert import get_state
from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_scene import Rig
from training.auto_reference import DATA, OUT, angles, held, image, scene, setup, step


@torch.inference_mode()
def run():
    setup()
    seed = 318580
    m = load_grasp(OUT / "u06.pt")
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    try:
        for i in range(8):
            origin = scene(s, rig, seed, i)
            state = m.initial(angles(s))
            trace = np.load(Path("outputs/autonomous") / f"u06-{seed}" / f"{i:02}.npy")
            goal = torch.eye(4)[[i % 4]]
            poses = []
            for row in trace:
                poses.append(s.data.qpos.copy())
                w = image(s)
                q = angles(s)
                act, end, state = m(w, q, goal, state)
                np.testing.assert_array_equal(q[0].numpy(), row[:6])
                np.testing.assert_array_equal(act[0].numpy(), row[6:12])
                if end.item() > 0:
                    break
                step(s, act)
            assert end.item() > 0 and held(s, i, origin)[0]
            att, ix, features, _ = m.attention(state[3])
            mode, _, _ = m.readout(att, ix, features, goal)
            np.savez_compressed(
                DATA / f"held{i}.npz",
                mode=mode.numpy(),
                optics=state[-1].numpy(),
                physics=get_state(s),
                poses=poses,
            )
            print("recorded", i, len(poses), "grasp", int(mode.argmax()), flush=True)
    finally:
        s.close()


if __name__ == "__main__":
    run()
