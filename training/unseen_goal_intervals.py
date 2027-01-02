"""U325. Assess all completed transitions from sealed full episodes, offline."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate import checksum
from training.unseen_music_replay import PROJECT, WORK

ROOT = Path("outputs/unseen/u325")


def trials():
    (folder,) = Path("outputs/unseen/u223").glob("acceptance-*")
    assert checksum(PROJECT / "results.json") == checksum(folder / "results.json")
    for row in json.loads((folder / "results.json").read_text())["trials"]:
        i = row["index"]
        trace = folder / f"{i:02}.npz"
        assert checksum(trace) == row["trace_sha256"]
        path = ROOT / f"{i:02}.rgb"
        with np.load(trace) as z:
            yield row, z["qpos"], z["sha256"][:, 0], path


def render():
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from sim import CUBES
    from training.closed_mount import RandomMount

    ROOT.mkdir(parents=True, exist_ok=True)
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
        for row, q, hashes, path in trials():
            slots = [c["identity"] - 8 for c in row["cards"]]
            assert sorted(slots) == [0, 1, 2, 3]
            env.model.geom_matid[plates] = mats[slots]
            env.reset("scatter_0")
            rig.vary(int(row["seed"]), row["index"])
            marker = path.with_suffix(".sha256")
            if marker.exists():
                assert path.stat().st_size == len(
                    hashes
                ) * 60 * 24 * 3 and marker.read_text() == checksum(path)
                continue
            with path.open("wb") as stream:
                for t, expected in enumerate(hashes):
                    env.data.qpos[:] = q[t]
                    mujoco.mj_forward(env.model, env.data)
                    rgb = env.frames(["top"])["top"]
                    assert hashlib.sha256(rgb.tobytes()).hexdigest() == expected, (
                        path,
                        t,
                    )
                    stream.write(rgb[1::4, 1:97:4].tobytes())
            marker.write_text(checksum(path))
            print(row["index"], "matched", len(hashes), marker.read_text(), flush=True)
    finally:
        env.close()


def check():
    import torch

    from reference_policy import load
    from training.kit_data import prepare
    from training.unseen_history_package import OUT
    from training.unseen_mounted_clips import first_return
    from training.unseen_temporal_return import encode, first, sequence

    prepare()
    net = load(OUT)
    b = net.brain
    count, early, missing, total = 0, 0, 0, 0
    with torch.inference_mode():
        for row, q, hashes, path in trials():
            assert checksum(path) == path.with_suffix(".sha256").read_text()
            total += len(hashes)
            patches = np.memmap(
                path, dtype=np.uint8, mode="c", shape=(len(hashes), 60, 24, 3)
            )
            encoded = encode(b.idle, torch.from_numpy(patches)[None])
            assert int(first(b.opportunity, encoded).argmax(1)) == 1
            timing = []
            for (start, _, _), (stop, _, _) in itertools.pairwise(row["decisions"]):
                # The actual goal transition resets the recurrent opportunity memory.
                # No future event or numerical joint measurement enters the layer.
                y = sequence(b.opportunity, encoded[:, start + 1 : stop + 1]).argmax(2)[
                    0
                ]
                hit = y.nonzero().flatten()
                count += 1
                if not len(hit):
                    missing += 1
                    timing.append(None)
                    continue
                t = int(hit[0]) + 1
                safe = first_return(q[start : stop + 1], q[0], t)
                early += int(not safe)
                timing.append([start + t - stop, safe])
            print(row["index"], "delta and physical return", timing, flush=True)
    assert total == 42965
    print(
        "images",
        total,
        "intervals",
        count,
        "early",
        early,
        "missed",
        missing,
        "passed",
        early == 0 and missing <= 0.05 * count,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["render", "check"])
    {"render": render, "check": check}[p.parse_args().task]()
