"""Read the old training-only archive, rejecting incompatible boundaries and recoveries."""

import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

LENGTHS = (171, 396, 168)
ARCHIVE = Path("downloads/sources/teacher.zip")


def clean():
    with zipfile.ZipFile(ARCHIVE) as archive:
        for path in archive.namelist():
            if not path.endswith(".npz"):
                continue
            seed, _index = map(int, Path(path).stem.split("-"))
            if not 0 <= seed < 2**62:
                raise ValueError(path)
            with np.load(BytesIO(archive.read(path)), allow_pickle=False) as src:
                turns = src["turns"]
                a = src["action"]
                if len(a) != 4 * 339 + 396 * sum(turns) or "past_joints" in src:
                    continue
                steps = []
                t = 0
                for cell, n in enumerate(turns):
                    for skill in [0] + [1] * n + [2]:
                        steps.append((t, skill, cell))
                        t += LENGTHS[skill]
                steps.append((t, 3, 4))
                assert all(
                    a[t + 53, 5] < 0 and a[t + 52, 5] > 1 if s == 0 else True
                    for t, s, c in steps
                )
                yield {
                    "name": Path(path).stem,
                    "q": src["qpos"],
                    "a": a,
                    "steps": steps,
                    "command": src["command"].item(),
                    "key": src["key"].item(),
                    "initial": src["initial"],
                }


def render(count):
    import mujoco
    from PIL import Image

    from sim import Sim

    out = Path("data/baseline")
    out.mkdir(exist_ok=True, parents=True)
    env = Sim(light_render=True)
    for i, episode in enumerate(clean()):
        if i >= count:
            break
        dest = out / (episode["name"] + ".npz")
        if dest.exists():
            continue
        env.reset(episode["key"])
        rgbs, q = [], []
        for t, skill, cell in episode["steps"]:
            env.data.qpos[:] = episode["q"][min(t, len(episode["q"]) - 1)]
            mujoco.mj_forward(env.model, env.data)
            rgbs.append(
                [
                    np.array(Image.fromarray(x).resize((112, 84)))
                    for x in env.frames().values()
                ]
            )
            q.append(env.data.qpos[:6].copy())
        np.savez(dest, rgb=rgbs, joints=q)
        print(i, dest)
    env.close()


if __name__ == "__main__":
    render(36)
