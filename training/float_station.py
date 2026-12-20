"""Measure intermediate contacts on development traces and clearance on random starts."""

import numpy as np

from expert.expert import REGRASP_CENTER
from pixel_layout import sample


def run():
    seen = []
    for index in (6, 7):
        with np.load(f"outputs/float/f13/{index:02}.npz") as f:
            p = f["qpos"][:-31, 6:].reshape(-1, 4, 7)[:, :, :3]
            token = f["latent"][:, 0].astype(int)
            obj = f["goal"][:, 0].astype(int)
        for k in np.flatnonzero(
            (token >= 22) & (token < 58) & (np.roll(token, 1) != token)
        ):
            c = obj[k]
            pos = p[:k, c]
            active = pos[:, 2] > 0.052
            down = np.flatnonzero((pos[:, 2] < 0.023) & np.maximum.accumulate(active))
            if len(down):
                end = pos[down[-1], :2]
                seen.append(end)
                print(
                    index,
                    c,
                    "contact mm",
                    (end * 1000).round(2),
                    "distance mm",
                    np.round(np.linalg.norm(end - REGRASP_CENTER) * 1000, 2),
                )
    xy = np.stack([sample(172343, i)[0] for i in range(192)])
    contact = np.median(seen, axis=0)
    print("observed median mm", contact * 1000)
    d = np.abs(xy - contact).max(-1)
    for r in (0.044, 0.050, 0.056):
        print(
            "clearance",
            r,
            "obstructed except 0",
            np.sum(d[:, 1:].min(-1) < r),
            "of",
            len(d),
        )


if __name__ == "__main__":
    run()
