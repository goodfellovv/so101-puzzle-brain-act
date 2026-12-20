"""Diagnose position, yaw and image decisions on development traces only."""

import json
from pathlib import Path

import numpy as np
import torch

from brain_act.floating import load
from floating_scene import remove_tape, score_at
from pixel_render import PixelSim
from robust_scene import Rig
from task import GOALS
from training.float_data import OUT, frame


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = load(OUT / "f26.pt").brain
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    try:
        for i, k in [(26, 4077), (37, 4160), (40, 4160), (40, 4660)]:
            f = np.load(f"outputs/float/f{i}/07.npz")
            t = json.loads(Path(f"outputs/float/f{i}/07.json").read_text())
            ref = m.adapt.encode(
                torch.from_numpy(f["top0"]).permute(2, 0, 1)[None].float() / 255
            )
            s.data.qpos[:] = f["qpos"][k]
            rig.apply(t["conditions"])
            top = m.adapt.correct(frame(s), ref)
            site = torch.from_numpy(f["site"][:1]).float()
            face = torch.eye(6)[GOALS["виноград"][0][1]][None]
            pred = m.board(top, face, site)
            score = score_at(s, "виноград", site[0].numpy())
            print(
                "F",
                i,
                k,
                "success",
                score["success"],
                "withdrawn",
                score["withdrawn"],
                "pred",
                pred.numpy().round(4),
                flush=True,
            )
            print(
                "metrics",
                [
                    (
                        c["success"],
                        round(c["center_error_mm"], 3),
                        round(c["yaw_error_deg"], 2),
                    )
                    for c in score["cells"]
                ],
                flush=True,
            )
    finally:
        s.close()


if __name__ == "__main__":
    run()
