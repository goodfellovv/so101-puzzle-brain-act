"""U279. Audit decisions on exact wrist RGB pairs. No simulation input to the head."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("outputs/unseen/u279")
WORK = ROOT / "scene"
PROJECT = Path("experiments/unseen/u223")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records():
    (folder,) = Path("outputs/unseen/u223").glob("acceptance-*")
    assert digest(PROJECT / "plan.json") == digest(folder / "plan.json")
    rows = json.loads((folder / "results.json").read_text())["trials"]
    assert len(rows) == 10
    for i, row in enumerate(rows):
        source = folder / f"{i:02}.npz"
        assert row["index"] == i and digest(source) == row["trace_sha256"]
        with np.load(source) as trace:
            q, hashes = trace["qpos"], trace["sha256"]
        seen = set()
        for t, _, g in row["decisions"]:
            if g is None:
                continue
            repeat = g[0] in seen
            seen.add(g[0])
            if t + 54 >= len(hashes):
                print("incomplete", i, t, flush=True)
                continue
            yield row, q, hashes, t, g, repeat


def stage_scene():
    from reference_scene import stage

    plan = json.loads((PROJECT / "plan.json").read_text())
    kit = list(map(Path, plan["kit"]))
    assert all(digest(path) == plan["frozen"][str(path)] for path in kit)
    WORK.mkdir(exist_ok=True, parents=True)
    if not (WORK / "scene.xml").exists():
        stage(WORK, *kit, public=True)


def path(i, t):
    return ROOT / f"{i:02}-{t:04}.rgb"


def render():
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from sim import CUBES
    from training.closed_mount import RandomMount

    env = PixelSim(path=WORK / "scene.xml")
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
        rig = RandomMount(env)
        last = None
        count = 0
        for row, q, hashes, t, _, _ in records():
            i = row["index"]
            if last != i:
                ids = [card["identity"] - 8 for card in row["cards"]]
                assert sorted(ids) == [0, 1, 2, 3]
                env.model.geom_matid[plates] = mats[ids]
                env.reset("scatter_0")
                rig.vary(int(row["seed"]), i)
                last = i
            for tick in (0, t + 27, t + 54):
                dest = path(i, tick)
                if dest.exists():
                    assert digest(dest) == hashes[tick, 1]
                    continue
                env.data.qpos[:] = q[tick]
                mujoco.mj_forward(env.model, env.data)
                payload = env.frames(["wrist"])["wrist"].tobytes()
                assert hashlib.sha256(payload).hexdigest() == hashes[tick, 1], (i, tick)
                dest.write_bytes(payload)
                count += 1
        print("new frames", count, "total", len(list(ROOT.glob("*.rgb"))), flush=True)
    finally:
        env.close()


def measure():
    import torch

    from reference_policy import load
    from sim import CELL_CENTERS
    from training.kit_data import prepare
    from training.unseen_fruit_guard import guarded, score

    prepare()
    plan = json.loads((PROJECT / "plan.json").read_text())
    weights = Path("checkpoints/unseen/u223.pt")
    assert digest(weights) == plan["frozen"][str(weights)]
    net = load(weights)
    head = guarded()
    first, active = 0, 0
    repeats, distinct = {}, set()
    absent, errors = 0, 0
    with torch.inference_mode():
        for row, q, hashes, t, goal, repeat in records():
            i = row["index"]
            part, face = goal[:2]
            frames = [path(i, j) for j in (0, t + 27, t + 54)]
            assert [digest(f) for f in frames] == hashes[
                [0, t + 27, t + 54], 1
            ].tolist()
            rgb = np.stack(
                [np.fromfile(f, np.uint8).reshape(240, 320, 3) for f in frames]
            )
            pred = score(
                head,
                net.act,
                net.brain.board.prototype,
                rgb,
                [part, face + 12, *row["site"]],
            )
            # Only score the physical separation after the neural prediction.
            (body,) = [c["body"] for c in row["cards"] if c["part"] == part]
            xy = q[t, 6:].reshape(4, 7)[body, :2]
            d = float(np.linalg.norm(xy - row["site"] - CELL_CENTERS[part]) * 1000)
            absent += d > 50
            errors += int(d > 50 and pred[-1])
            distinct.add(i)
            if repeat:
                repeats.setdefault(i, pred[-1])
            else:
                first += 1
                active += pred[-1]
            print(
                "request",
                i,
                t,
                part,
                "repeat",
                repeat,
                "heads",
                pred,
                "mm",
                round(d, 3),
                flush=True,
            )
    passed = len(distinct) == 10 and active == 0 and all(repeats.get(i) for i in (3, 6))
    print(
        "first",
        first,
        "enabled",
        active,
        "first repeated",
        repeats,
        "original criterion",
        passed,
    )
    print("absent", absent, "enabled", errors, "zero errors", errors == 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("stage", "render", "measure"))
    {"stage": stage_scene, "render": render, "measure": measure}[p.parse_args().task]()
