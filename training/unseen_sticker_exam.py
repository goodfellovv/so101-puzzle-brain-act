"""U337. Validate physical scoring independently of the visual memory builder."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluate import checksum, write
from pixel_layout import layout, set_cubes
from sim import CELL_CENTERS, CUBES, Sim
from task import table_height
from training.unseen_stickers import KIT, OUT, commands, protocol, score

STICKERS = Path("experiments/unseen/u334/layout.json")
DEST = Path("outputs/unseen/u337")
SCENE = DEST / "scene"
SEED = 140712934


def table():
    data = json.loads(STICKERS.read_text())
    assert data == protocol()["layout"]
    return data


def setup():
    from reference_scene import stage

    SCENE.mkdir(exist_ok=True, parents=True)
    stage(SCENE, *KIT, public=True, stickers=table())
    print("physical table", checksum(STICKERS), flush=True)


def grading():
    from library_series import STICKERS as DIST
    from library_series import cases, frozen
    from library_trial import KitTask
    from sticker_registration import standard

    config = table()
    assert cases(SEED, DIST) == cases(SEED, "unseen-full-v1")
    files = frozen(OUT, DIST, [*KIT, STICKERS])
    for key in (OUT, STICKERS, *KIT):
        assert files[str(key)] == checksum(key)
    env = Sim(render=False, light_render=True)
    try:
        site = np.array([0.22, 0.012])
        cells = site + CELL_CENTERS
        samples = {
            "inventory": np.array([1] * 4 + [0] * 4 + [1]),
            "collection": np.array([0, 0, 1]),
        }
        ids = [11, 8, 10, 9]
        for pic in range(6):
            task = KitTask(12 + pic, ids)
            usual = KitTask(12 + pic, ids)
            usual.stickers = standard()
            assert [task.placement(k) for k in ids] == [usual.placement(k) for k in ids]
            task.stickers = config
            physical = [config[k % 4] for k in ids]
            indexes = [[v[0] for v in group].index(pic) for group in physical]
            first = [group[j] for group, j in zip(physical, indexes, strict=True)]
            parts = [q for _, q, _ in first]
            turns = [k for _, _, k in first]
            assert [task.placement(k) for k in ids] == list(
                zip(parts, indexes, turns, strict=True)
            )
            for bad in ("none", "cell", "plate", "rotation"):
                env.reset("scatter_0")
                p = cells[parts].copy()
                face = np.array(indexes)
                yaw = -np.array(turns) * np.pi / 2
                if bad == "cell":
                    p = np.roll(p, 1, axis=0)
                if bad == "plate":
                    face = (face + 1) % 6
                if bad == "rotation":
                    yaw += np.pi / 2
                set_cubes(env, p, face, yaw)
                for name in CUBES:
                    env.data.joint(name + "_free").qpos[2] = table_height(env) + 0.01997
                mujoco.mj_forward(env.model, env.data)
                report = task.score(env, site, env.data.qpos.copy()[None], samples, [])
                assert report["placed"] == ([0, 1, 2, 3] if bad == "none" else []), (
                    pic,
                    bad,
                    report["cards"],
                )
    finally:
        env.close()
    print("grading positives 24 negatives 72 standard 24", flush=True)


def render():
    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from training.closed_mount import RandomMount

    env = PixelSim(path=SCENE / "scene.xml")
    try:
        remove_tape(env)
        plates = np.array(
            [
                [env.model.geom(f"{cube}_face_{j}").id for j in range(6)]
                for cube in CUBES
            ]
        )
        mats = np.array(
            [env.model.material(f"custom_{i}").id for i in range(24)]
        ).reshape(4, 6)
        for i in range(12):
            slots = np.random.default_rng([SEED, i, 337]).permutation(4)
            env.model.geom_matid[plates] = mats[slots]
            layout(env, SEED, i, None)
            RandomMount(env).vary(SEED, i, shifted=True)
            shots = env.frames(["top", "wrist"])
            np.savez(
                DEST / f"{i:02}.npz",
                **shots,
                q=env.data.qpos[env._joint_qpos],
                slots=slots,
            )
    finally:
        env.close()
    print("physical views 24", flush=True)


def predict():
    import torch

    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    net = load(OUT)
    records = []
    with torch.inference_mode():
        prompts = list(commands())
        for i in range(12):
            with np.load(DEST / f"{i:02}.npz") as z:
                rgb = [z[k] for k in ("top", "wrist")]
                obs = (
                    *map(torch.from_numpy, rgb),
                    torch.from_numpy(z["q"]).float()[None],
                )
                row = score(net, obs, prompts[i % 6], [0, 1, 2, 3], i % 6)
                row.update(
                    slots=z["slots"].tolist(),
                    picture=i % 6,
                    hashes=[hashlib.sha256(a.tobytes()).hexdigest() for a in rgb],
                )
                records.append(row)
    hits = sum(r["correct"] for r in records)
    write(
        DEST / "first.json",
        {"seed": SEED, "weights": checksum(OUT), "correct": hits, "trials": records},
    )
    print("physical first", hits, "of", 12, "passed", hits >= 11, flush=True)


if __name__ == "__main__":
    jobs = {"setup": setup, "grading": grading, "render": render, "predict": predict}
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=list(jobs))
    jobs[parser.parse_args().job]()
