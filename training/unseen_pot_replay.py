"""U326–328. Verify feedback on a naturally occurring correction in U285/03."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from sim import CELL_CENTERS, CUBES

ROOT = Path("outputs/unseen/u326")
SCENE = ROOT / "scene"
RGB = ROOT / "observations.rgb"
START, CHOICE, STOP = 4073, 4127, 4420
SHAPE = (2, 240, 320, 3)
U285 = "aea246ae70a444660126d6d9f1469cc75b0ee7815a8a667a37f0f94dac15bcb5"
U318 = "1b5a8271dd8854d06c58a317dc4cdb82c5bc89f36cfa42392a763553874d5a8e"


def trace():
    (folder,) = Path("outputs/unseen/u285").glob("acceptance-*")
    assert checksum(folder / "plan.json") == checksum(
        Path("experiments/unseen/u285/plan.json")
    )
    row = json.loads((folder / "03.json").read_text())
    path = folder / "03.npz"
    assert row["index"] == 3 and row["weights"] == U285 and row["success"]
    assert row["command"] == "Собери кастрюлю." and row["steps"] == STOP
    assert row["decisions"][-2:] == [
        [START, "advance", [1, 1, 0, 1]],
        [STOP, "stop", None],
    ]
    assert row["trace_sha256"] == checksum(path)
    with np.load(path) as f:
        return row, {
            k: f[k]
            for k in ("qpos", "sha256", "goal", "site", "raw", "action", "event")
        }


def prepare_scene():
    from reference_scene import stage

    plan = json.loads(Path("experiments/unseen/u285/plan.json").read_text())
    kit = list(map(Path, plan["kit"]))
    assert all(checksum(f) == plan["frozen"][str(f)] for f in kit)
    SCENE.mkdir(exist_ok=True, parents=True)
    if not (SCENE / "scene.xml").exists():
        stage(SCENE, *kit, public=True)


def check_images(views, expected):
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in views] == expected.tolist()


def render():
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from training.closed_mount import RandomMount

    row, z = trace()
    env = PixelSim(path=SCENE / "scene.xml")
    try:
        remove_tape(env)
        plates = np.array(
            [
                [env.model.geom(f"{cube}_face_{f}").id for f in range(6)]
                for cube in CUBES
            ]
        )
        mats = np.array(
            [env.model.material(f"custom_{j}").id for j in range(24)]
        ).reshape(4, 6)
        slots = [card["identity"] - 8 for card in row["cards"]]
        assert sorted(slots) == [0, 1, 2, 3]
        env.model.geom_matid[plates] = mats[slots]
        env.reset("scatter_0")
        RandomMount(env).vary(int(row["seed"]), row["index"])
        limits = env.model.actuator_ctrlrange[env._actuators].T
        np.testing.assert_array_equal(
            z["action"], np.clip(z["raw"][:-1].astype(float), *limits)
        )
        with RGB.open("wb") as stream:
            for t in range(STOP + 1):
                env.data.qpos[:] = z["qpos"][t]
                mujoco.mj_forward(env.model, env.data)
                obs = env.frames(["top", "wrist"])
                views = [obs["top"], obs["wrist"]]
                check_images(views, z["sha256"][t])
                for v in views:
                    stream.write(v.tobytes())
                if (t + 1) % 1000 == 0:
                    print("views", t + 1, flush=True)
        assert RGB.stat().st_size == np.prod(SHAPE) * (STOP + 1)
        print("matched", (STOP + 1) * 2, flush=True)
    finally:
        env.close()


def distances(row, z):
    order = np.argsort([c["part"] for c in row["cards"]])
    p = z["qpos"][:, 6:].reshape(-1, 4, 7)[:, order, :3]
    xy = (
        np.linalg.norm(p[:, :, :2] - row["site"] - np.asarray(CELL_CENTERS), axis=2)
        * 1000
    )
    peak = p[START : STOP + 1, :, 2].max(0) * 1000
    return xy, peak


def replay(extended=False, *, measure=False):
    import torch

    from brain_act.neural import text_input
    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    row, z = trace()
    model = Path("checkpoints/unseen") / ("u318.pt" if extended else "u285.pt")
    weights = checksum(model)
    assert weights == (U318 if extended else U285)
    net = load(model)
    state = net.initial()
    text = text_input(row["command"])
    evidence = {}
    issued = []
    difference = None
    worst = np.zeros(6)
    first_change = None
    assert not measure or extended
    with RGB.open("rb") as stream, torch.inference_mode():
        data = np.empty(SHAPE, dtype=np.uint8)
        for t in range(STOP + 1):
            assert stream.readinto(data) == data.nbytes
            check_images(data, z["sha256"][t])
            top, hand = map(torch.from_numpy, data)
            if t == 0:
                first = hand.clone()
            q = torch.tensor(z["qpos"][t, :6], dtype=torch.float32)[None]
            old = state
            event, goal, u, state = net(text, top, hand, q, old)
            fields = [int(g.argmax()) for g in goal[:, :22].split([4, 6, 4, 8], 1)]
            error = np.abs(u[0].numpy() - z["raw"][t])
            worst = np.maximum(worst, error)
            if measure and first_change is None and np.any(error):
                first_change = {"tick": t, "errors_rad": error.tolist()}
                print("first", first_change, flush=True)
            ok = {
                "event": int(event) == int(z["event"][t]),
                "action": bool(error.max() <= (0.001 if measure else 0.0)),
                "fields": t == STOP or fields == z["goal"][t].tolist(),
                "site": np.array_equal(goal[0, 22:24].numpy(), z["site"][t]),
                "collection": torch.where(goal[0, 24:] > 0.5)[0].tolist()
                == [7 if extended else 2],
            }
            if not all(ok.values()):
                difference = {"tick": t, "failed": [k for k, v in ok.items() if not v]}
                print("difference", difference, flush=True)
                break
            route = float(state[1][3][0, net.act.base_width])
            if route > 0.5:
                issued.append(t)
            if t == CHOICE:
                alt = net(text, top, first, q, old)
                assert torch.equal(alt[1], goal) and int(alt[0]) == int(event)
                evidence = {
                    "tick": t,
                    "input_sha256": z["sha256"][t].tolist(),
                    "q": q[0].tolist(),
                    "target": fields,
                    "site": goal[0, 22:24].tolist(),
                    "raw": u[0].tolist(),
                    "action": z["action"][t].tolist(),
                    "route": route,
                    "first_wrist_raw": alt[2][0].tolist(),
                    "first_wrist_route": float(alt[3][1][3][0, net.act.base_width]),
                    "max_change_rad": float((u - alt[2]).abs().max()),
                }
                print("choice", evidence, flush=True)
            if (t + 1) % 500 == 0:
                print("within tolerance" if measure else "identical", t + 1, flush=True)
    if measure:
        diagnostic = {
            "weights": weights,
            "trace": row["trace_sha256"],
            "tolerance_rad": 0.001,
            "first": first_change,
            "difference": difference,
            "max_rad": worst.tolist(),
            "compared": t + 1,
            "passed": difference is None,
        }
        write(ROOT / "u332.json", diagnostic)
        print(diagnostic, flush=True)
        return
    xy, peak = distances(row, z)
    correct = bool(
        difference is None
        and issued == list(range(CHOICE, STOP + 1))
        and evidence["max_change_rad"] > 0.001
        and xy[STOP, 1] < xy[START, 1]
        and xy[STOP].max() <= 2
        and peak.max() < 45
    )
    report = {
        "index": 3,
        "weights": weights,
        "trace": row["trace_sha256"],
        "command": row["command"],
        "same": difference["tick"] if difference else STOP + 1,
        "difference": difference,
        "choice": evidence,
        "correction_ticks": len(issued),
        "start_mm": xy[START].tolist(),
        "stop_mm": xy[STOP].tolist(),
        "peak_mm": peak.tolist(),
        "passed": correct,
    }
    write(ROOT / ("u328.json" if extended else "u326.json"), report)
    print(
        "equal",
        report["same"],
        "correction",
        len(issued),
        "passed",
        correct,
        flush=True,
    )


def movie(output):
    from training.closed_video import encode, font
    from training.unseen_correction_film import draw

    row, z = trace()
    record = json.loads((ROOT / "u326.json").read_text())
    assert record["same"] == STOP + 1 and record["passed"]
    xy, _ = distances(row, z)
    ticks = sorted(set(range(START - 60, STOP, 4)) | {START, CHOICE, STOP})
    frames = np.memmap(RGB, dtype=np.uint8, shape=(STOP + 1, *SHAPE), mode="r")
    fonts = font(34, True), font(24, True), font(19), font(24)
    p = encode(output, 1344, 890)
    count = 0
    try:
        for t in ticks:
            check_images(frames[t], z["sha256"][t])
            delta = {t: float(xy[t, 1])} if t >= START else {}
            caption = (
                "Две детали вышли за допуск. Сеть выбрала верхнюю правую часть."
                if t >= START
                else "Рука заканчивает первый проход по четырём деталям."
            )
            image = draw(
                frames[t],
                t,
                row,
                z["raw"][t],
                z["action"][t] if t < STOP else None,
                delta,
                fonts,
                series="U285",
                caption=caption,
                target="Цель   ·   верхняя левая часть",
                correction_at=START,
            )
            for _ in range({START: 45, CHOICE: 55, STOP: 66}.get(t, 1)):
                p.stdin.write(image.tobytes())
                count += 1
    finally:
        p.stdin.close()
        rc = p.wait()
    assert rc == 0
    print(
        "verified views", len(ticks) * 2, "frames", count, checksum(output), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "job", choices=("stage", "render", "replay", "extended", "measure", "movie")
    )
    p.add_argument("--video", type=Path)
    opt = p.parse_args()
    {
        "stage": prepare_scene,
        "render": render,
        "replay": replay,
        "extended": lambda: replay(True),
        "measure": lambda: replay(True, measure=True),
        "movie": lambda: movie(opt.video),
    }[opt.job]()
