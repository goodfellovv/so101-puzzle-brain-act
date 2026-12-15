"""Generate supervised camera data from training layouts and DAgger holds only."""

from pathlib import Path

import mujoco
import numpy as np

from sim import CUBES, Sim
from task import cell_xy, face_yaw, layout, top_face
from training.rollin import diagnostics, set_state


def collect(folder=Path("data/hierarchy")):
    folder.mkdir(exist_ok=True, parents=True)
    s = Sim()
    try:
        for i in range(120):
            path = folder / f"top{i:03d}.npz"
            if path.exists():
                continue
            key = layout(s, 85121, i, "груша")
            labels = []
            for j, name in enumerate(CUBES):
                cube = s.data.body(name)
                f = top_face(cube)
                y = face_yaw(cube, f)
                q = round(y * 2 / np.pi)
                labels.append(np.r_[cube.xpos[:2], f, q % 4, y - q * np.pi / 2])
                if i >= 80 and (i % 16) & (1 << j):
                    s.data.joint(name + "_free").qpos[:2] = cell_xy(s, j)
            mujoco.mj_forward(s.model, s.data)
            rgb = s.frames(["top"])["top"]
            np.savez_compressed(
                path,
                rgb=rgb,
                labels=labels,
                cluster=int(key[-1]),
                flags=0 if i < 80 else i % 16,
            )
            if i % 10 == 0:
                print("top", i)
        for part in (0, 8):
            f = np.load(f"data/D04{part}.npz")
            for i, ((m, a, b), state) in enumerate(zip(f["meta"], f["states"])):
                if a == 9:
                    continue
                path = folder / f"grip{part}-{i:03d}.npz"
                if path.exists():
                    continue
                set_state(s, state)
                d = diagnostics(s, m % 4)[0]
                rgb = s.frames(["wrist"])["wrist"]
                np.savez_compressed(path, rgb=rgb, position=d, mode=a if b == 9 else b)
                if i % 10 == 1:
                    print("grip", part, i)
    finally:
        s.close()


if __name__ == "__main__":
    collect()
