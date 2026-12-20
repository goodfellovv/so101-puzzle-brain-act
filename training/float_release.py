"""Isolated simulation assay on training-only grip states, before closed-loop rollouts."""

import numpy as np
import torch

from brain_act.adapted import load
from brain_act.floating import FreeDecoder
from floating_scene import remove_tape
from pixel_layout import layout
from pixel_render import PixelSim
from robust_scene import Rig, sample
from sim import FACE_NORMALS, FACE_RIGHT
from task import yaw_of
from training.float_actions import BOUNDS
from training.float_data import BASE, DATA, OUT
from training.float_teacher import measure, populate
from training.neural_probe import image
from training.rollin import diagnostics


@torch.inference_mode()
def run(
    adapt=False,
    heldout=False,
    edges=False,
    new=False,
    shrink=False,
    varied=False,
    fine=False,
    gap=False,
):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = load(BASE).act
    if adapt:
        m.contact.shift.load_state_dict(
            torch.load(OUT / ("varied.pt" if varied else "shift.pt"), weights_only=True)
        )
    if fine:
        from training.float_fine import network

        vision = network().eval()
        vision.load_state_dict(torch.load(OUT / "fine.pt", weights_only=True))
    dec = FreeDecoder().eval()
    dec.load_state_dict(
        torch.load(
            OUT
            / (
                "gap.pt"
                if gap
                else "shrink.pt"
                if shrink
                else "edges.pt"
                if edges
                else "decoder.pt"
            ),
            weights_only=True,
        ),
        assign=True,
    )
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    rng = np.random.default_rng(
        9235483 if new else 283123 if heldout else 847121 if adapt else 763439
    )
    rows = []
    try:
        for part in (0, 8):
            f = np.load(f"data/D04{part}.npz")
            for (key, g, h), state in zip(f["meta"], f["states"], strict=True):
                if g == 9:
                    continue
                c = int(key % 4)
                last = int((g if h == 9 else h) + 1)
                x = torch.cat(
                    [
                        torch.eye(4)[c].expand(24, -1),
                        torch.eye(24),
                        torch.eye(4)[last].expand(24, -1),
                    ],
                    1,
                )
                for rot in m.contact.motor(x).argmax(1).unique().tolist():
                    if rot < 3 or len(rows) >= (252 if adapt else 192):
                        continue
                    site = rng.uniform(*BOUNDS)
                    code = c * 9 + last * 3 + rot - 3
                    layout(s, 760562, len(rows), "яблоко")
                    rig.apply(
                        sample(
                            8395413
                            if new
                            else 817893
                            if heldout
                            else 813894
                            if adapt
                            else 760562,
                            len(rows),
                        )
                    )
                    ref = m.adapt.encode(image(s.frames(["wrist"])["wrist"]))
                    populate(s, state, c, site)
                    d, _, r, held = diagnostics(s, c)
                    if not held:
                        continue
                    face = int(np.argmax(FACE_NORMALS @ r[2]))
                    yaw = (rot - 4) * np.pi / 2 + yaw_of(r @ FACE_RIGHT[face])
                    raw = image(s.frames(["wrist"])["wrist"])
                    inp = m.adapt.correct(raw, ref)[:, :, ::2, ::2]
                    shift = m.contact.vision(inp)[1]
                    if fine:
                        gray = inp[:, :, 0:96, 40:120].mean(1, keepdim=True)
                        crop = torch.nn.functional.avg_pool2d(gray, 2)
                        shift = vision(((crop - 0.4) * 3).flatten(1))
                    visual = m.wrist(inp)
                    z = torch.zeros(1, 6)
                    z[0, 0] = shift
                    q = torch.tensor(s.data.qpos[:6], dtype=torch.float32)[None]
                    pred = (
                        dec(
                            torch.eye(64)[22 + code].expand(10, -1),
                            torch.eye(18)[:10],
                            z.expand(10, -1),
                            visual.expand(10, -1),
                            q.expand(10, -1),
                            torch.tensor(site, dtype=torch.float32).expand(10, -1),
                        )
                        .reshape(-1, 6)
                        .numpy()[:156]
                    )
                    for cmd in np.clip(pred, *s.model.actuator_ctrlrange.T):
                        s.step(cmd, render=False, telemetry=False)
                    ok, stats = measure(s, c, site, face, yaw)
                    other = all(measure(s, j, site, 0, 0)[0] for j in range(c))
                    rows.append(
                        [
                            code,
                            c,
                            *site,
                            d[1],
                            shift.item(),
                            *stats,
                            ok,
                            other,
                            ok and other,
                        ]
                    )
                    if len(rows) % 24 == 0:
                        print("placed", len(rows), sum(x[-1] for x in rows), flush=True)
    finally:
        s.close()
    d = np.array(rows)
    np.save(
        DATA
        / (
            ("gap_new.npy" if new else "gap_old.npy")
            if gap
            else ("fine_new.npy" if new else "fine_old.npy")
            if fine
            else ("varied_new.npy" if new else "varied_old.npy")
            if varied
            else ("shrink_new.npy" if new else "shrink_old.npy")
            if shrink
            else "edge_test.npy"
            if edges
            else "control.npy"
            if new
            else "release.npy"
        ),
        d,
    )
    print(
        "success",
        len(rows),
        d[:, -3:].sum(0),
        "median/95 mm",
        np.percentile(np.linalg.norm(d[:, 6:8], axis=1), [50, 95]),
        flush=True,
    )
    for c in range(4):
        z = d[d[:, 1] == c]
        print(
            "cell",
            c,
            len(z),
            z[:, -1].sum(),
            "mean error",
            z[:, 6:8].mean(0).round(3),
            flush=True,
        )


if __name__ == "__main__":
    import sys

    shrink = "--shrink" in sys.argv
    heldout = (
        shrink
        or "--heldout" in sys.argv
        or "--new" in sys.argv
        or "--edges" in sys.argv
    )
    run(
        "--adapt" in sys.argv or heldout,
        heldout,
        "--edges" in sys.argv,
        "--new" in sys.argv,
        shrink,
        "--varied" in sys.argv,
        "--fine" in sys.argv,
        "--gap" in sys.argv,
    )
