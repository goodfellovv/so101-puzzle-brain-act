"""One ten-box benchmark. Dev photographs are disjoint from acceptance imagery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from library_series import (
    BOXES,
    PRINTS,
    REFERENCE,
    VARIETY,
    cases,
    frozen,
    kit_at,
    protocol,
    variety_files,
)
from training.unseen_stickers import score

DEST = Path("outputs/unseen/u351")
MODEL = Path("checkpoints/unseen/u343.pt")
DIGEST = "0db82cca61769b849989fe76fdc3669fc82a22c0c050500dddbb441e471357cc"
DEV = 754386


def schedule(seed):
    return {
        "distribution": VARIETY,
        "seed": str(seed),
        "cases": cases(seed, VARIETY),
        "kit": list(map(str, variety_files(seed))),
    }


def structure():
    orders = set()
    for seed in range(100):
        p = schedule(seed)
        lineup = [kit_at(p, i) for i in range(10)]
        ids = tuple(row[0].stem for row in lineup)
        assert sorted(ids) == list(BOXES)
        assert all(row[0].stem == row[1].stem for row in lineup)
        assert all((len(row) == 3) == (row[0].stem in PRINTS) for row in lineup)
        assert {k for k, _ in p["cases"]} == set(range(12, 18))
        assert len(p["cases"]) == 10 and all(n == 4 for _, n in p["cases"])
        orders.add(ids)
        for key in ("kit", "cases"):
            bad = p.copy()
            bad[key] = [*p[key][1:], p[key][0]]
            try:
                kit_at(bad, 0)
            except ValueError:
                continue
            raise AssertionError(f"Bad {key} accepted")
    assert len(orders) == 100
    print(
        "verified 100 distinct orders, 1000 boxes and 200 mismatched plans", flush=True
    )


def setup():
    import torch

    from reference_protocol import catalogue_index
    from reference_scene import layout_of, stage
    from training.kit_data import prepare
    from trio_scene import mix

    prepare()
    structure()
    plan = schedule(DEV)
    fixed = frozen(MODEL, VARIETY, plan["kit"])
    assert fixed[str(MODEL)] == DIGEST
    assert fixed == frozen(MODEL, VARIETY, variety_files(0))
    plan.update(frozen=fixed, factory=REFERENCE, acceptance=False)
    DEST.mkdir(parents=True, exist_ok=True)
    write(DEST / "plan.json", plan)
    contents = torch.load(MODEL, weights_only=True, mmap=True)
    rows = []
    for i, (j, n) in enumerate(plan["cases"]):
        spec = protocol(plan, MODEL, i)
        art, card, *turn = spec.kit
        slot = catalogue_index(contents, spec.metadata["sources"], spec.labels)
        assert (slot in contents["layout_banks"]) == bool(turn)
        sticker_map = layout_of(turn[0]) if turn else None
        folder = DEST / f"{i:02}"
        folder.mkdir(exist_ok=True, parents=True)
        stage(folder, art, card, public=True, stickers=sticker_map)
        pieces = mix(np.random.default_rng([DEV, i, 6513]), j // 6, n)
        assert sorted(pieces) == [8, 9, 10, 11]
        rows.append(
            {
                "index": i,
                "archive": art.stem,
                "slot": slot,
                "picture": j - 12,
                "command": spec.labels[j],
                "parts": (pieces - 8).tolist(),
            }
        )
    assert len({r["slot"] for r in rows}) == 10
    write(DEST / "rows.json", rows)
    print("ten different registered boxes; both changed schemes", flush=True)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def render():
    import mujoco
    from PIL import Image

    from floating_scene import remove_tape
    from pixel_layout import layout
    from pixel_render import PixelSim
    from sim import CUBES
    from training.closed_mount import RandomMount

    hashes = []
    env = PixelSim(path=DEST / "00/scene.xml")
    try:
        remove_tape(env)
        rig = RandomMount(env)
        m = env.model
        plates = np.array(
            [[m.geom(f"{cube}_face_{j}").id for j in range(6)] for cube in CUBES]
        )
        mats = np.array([m.material(f"custom_{j}").id for j in range(24)]).reshape(4, 6)
        for i, r in enumerate(json.loads((DEST / "rows.json").read_text())):
            env._renderer.close()
            for j, mat in enumerate(mats.flat):
                k = m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
                assert k >= 0 and m.tex_width[k] == m.tex_height[k] == 256
                start = m.tex_adr[k]
                channels = m.tex_nchannel[k]
                sheet = m.tex_data[start : start + 256 * 256 * channels].reshape(
                    256, 256, channels
                )
                with Image.open(DEST / f"{i:02}/textures/custom_{j}.png") as im:
                    rgb = np.asarray(im.convert("RGB"))[::-1]
                if i == 0:
                    assert np.array_equal(rgb, sheet[:, :, :3])
                sheet[:, :, :3] = rgb
            env._renderer = mujoco.Renderer(m, height=240, width=320)
            m.geom_matid[plates] = mats[r["parts"]]
            layout(env, DEV, i, None)
            rig.vary(DEV, i, shifted=True)
            shots = env.frames(["top", "wrist"])
            q = env.data.qpos[env._joint_qpos]
            hashes.append([digest(x) for x in [shots["top"], shots["wrist"], q]])
            if i == 0 and (DEST / "first_original.npz").exists():
                with np.load(DEST / "first_original.npz") as original:
                    assert all(
                        np.array_equal(original[k], v)
                        for k, v in {**shots, "q": q}.items()
                    )
                    print("matched original first observation", flush=True)
            np.savez(DEST / f"{i:02}.npz", **shots, q=q)
    finally:
        env.close()
    assert len({v[0] for v in hashes}) == 10
    write(DEST / "hashes.json", hashes)
    print("recorded 10 paired observations in MuJoCo", flush=True)


def predict():
    import torch

    from brain_act.neural import text_input
    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    assert checksum(MODEL) == DIGEST
    plan = json.loads((DEST / "plan.json").read_text())
    assert plan["frozen"] == frozen(MODEL, VARIETY, plan["kit"])
    hashes = json.loads((DEST / "hashes.json").read_text())
    rows = json.loads((DEST / "rows.json").read_text())
    with torch.inference_mode():
        net = load(MODEL)
        for i, r in enumerate(rows):
            with np.load(DEST / f"{i:02}.npz") as z:
                inputs = [z[key] for key in ("top", "wrist", "q")]
            assert [digest(x) for x in inputs] == hashes[i]
            top, hand, q = map(torch.from_numpy, inputs)
            answer = score(
                net,
                (top, hand, q[None].float()),
                text_input(r["command"]),
                [0, 1, 2, 3],
                r["picture"],
                slot=r["slot"],
            )
            answer["action"] &= answer["kit"] == [r["slot"]]
            r["answer"] = answer
            r["input"] = hashes[i]
            print(
                i,
                r["archive"],
                r["command"],
                answer["action"],
                answer["correct"],
                flush=True,
            )
    a = sum(r["answer"]["action"] for r in rows)
    b = sum(r["answer"]["correct"] for r in rows)
    result = {
        "first": a,
        "exact": b,
        "total": len(rows),
        "passed": a >= 9 and b >= 8 and len(rows) == 10,
    }
    write(
        DEST / "results.json",
        {"summary": result, "weights": DIGEST, "seed": DEV, "trials": rows},
    )
    print(result, flush=True)


if __name__ == "__main__":
    jobs = {"setup": setup, "render": render, "predict": predict}
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=list(jobs))
    jobs[parser.parse_args().job]()
