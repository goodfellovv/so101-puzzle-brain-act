"""U281. Test requests against multiple distractor kits on the first observation."""

import argparse
import hashlib
import json
import secrets
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import checksum, write

ROOT = Path("outputs/unseen/u281")
PLAN = ROOT / "plan.json"
WEIGHTS = Path("checkpoints/unseen/u280.pt")
DIGEST = "5e0d140a116e037428482114ca657c4ee0ef419259cdf15042eb747959abcc28"
ART = ROOT / "tiles.npy"


def cases(seed):
    for i in range(180):
        label, quantity = divmod(i, 5)
        target = label // 6
        rng = np.random.default_rng([seed, 281, i])
        need = 4 * target + rng.permutation(4)[:quantity]
        alien = rng.permutation([k for k in range(6) if k != target])[: 4 - quantity]
        other = 4 * alien + rng.integers(0, 4, size=len(alien))
        slots = rng.permutation(np.r_[need, other]).astype(int)
        yield [label, quantity, slots.tolist(), int(rng.integers(12))]


def prepare_plan():
    from training.kit_data import prepare
    from training.unseen_mixed import tiles
    from training.unseen_six import CARDS

    prepare()
    ROOT.mkdir(exist_ok=True, parents=True)
    assert checksum(WEIGHTS) == DIGEST
    images = np.stack([tiles(k, CARDS) for k in range(6)])
    assert images.shape == (6, 4, 6, 128, 128, 3)
    np.save(ART, images)
    if not PLAN.exists():
        seed = secrets.randbits(128)
        write(
            PLAN,
            {
                "seed": str(seed),
                "cases": list(cases(seed)),
                "weights": DIGEST,
                "textures": checksum(ART),
                "source": checksum(Path(__file__)),
            },
        )
    print("plan", checksum(PLAN), "seed", protocol()["seed"], flush=True)


def protocol():
    plan = json.loads(PLAN.read_text())
    assert plan["cases"] == list(cases(int(plan["seed"])))
    assert plan["weights"] == DIGEST == checksum(WEIGHTS)
    assert plan["source"] == checksum(Path(__file__))
    assert plan["textures"] == checksum(ART)
    return plan


def make():
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from sim import CUBES, SCENE_PATH

    tree = ET.parse(SCENE_PATH)
    assets = tree.find("asset")
    for t in assets.findall("texture"):
        if t.get("file"):
            t.attrib.pop("file")
            t.attrib.pop("vflip", None)
            t.attrib.update(builtin="flat", width="128", height="128")
    for j in range(144):
        key = f"kit_{j}"
        ET.SubElement(
            assets,
            "texture",
            name=key,
            type="2d",
            builtin="flat",
            width="128",
            height="128",
        )
        ET.SubElement(
            assets, "material", name=key, texture=key, specular="0", shininess="0"
        )
    with TemporaryDirectory() as d:
        local = Path(d)
        (local / "assets").symlink_to((SCENE_PATH.parent / "assets").resolve())
        tree.write(local / "scene.xml", encoding="utf-8")
        env = PixelSim(path=local / "scene.xml")
    remove_tape(env)
    env._renderer.close()
    m = env.model
    mat = np.array([m.material(f"kit_{j}").id for j in range(144)])
    texture = m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert len(set(texture)) == 144 and min(texture) >= 0
    prints = np.load(ART, mmap_mode="r").reshape(144, 128, 128, 3)
    for t, image in zip(texture, prints, strict=True):
        start, channels = m.tex_adr[t], m.tex_nchannel[t]
        buf = m.tex_data[start : start + 128 * 128 * channels].reshape(
            128, 128, channels
        )
        buf[:, :, :3] = image
    env._renderer = mujoco.Renderer(m, height=240, width=320)
    plates = np.array(
        [[m.geom(f"{cube}_face_{f}").id for f in range(6)] for cube in CUBES]
    )
    return env, plates, mat.reshape(24, 6)


def sensors(env, rig, seed, i):
    import mujoco

    from pixel_layout import sample, set_cubes
    from sim import CUBES

    rng = np.random.default_rng([seed, i, 5565])
    xy = rng.uniform(-0.003, 0.003, 2)
    angle = np.deg2rad(rng.uniform(-0.7, 0.7))
    offset = np.deg2rad(rng.uniform(-1.2, 1.2, 6))
    base = env.model.body("base")
    base.pos[:] = [*xy, 0]
    base.quat[:] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    mujoco.mj_setConst(env.model, env.data)
    env.reset("scatter_0")
    rig.vary(seed, i, shifted=True)
    set_cubes(env, *sample(seed, i))
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    angles = np.clip(env.data.qpos[:6] + offset, *env.model.jnt_range[:6].T)
    env.data.qpos[:6] = angles
    env.data.ctrl[env._actuators] = angles
    mujoco.mj_forward(env.model, env.data)
    rgb = env.frames(["top", "wrist"])
    return {
        "top": rgb["top"],
        "wrist": rgb["wrist"],
        "q": env.data.qpos[env._joint_qpos].copy(),
    }


def render():
    from training.closed_mount import RandomMount

    plan = protocol()
    env, plates, mat = make()
    try:
        rig = RandomMount(env)
        hashes = []
        for i, (_, _, slots, _) in enumerate(plan["cases"]):
            env.model.geom_matid[plates] = mat[slots]
            samples = sensors(env, rig, int(plan["seed"]), i)
            sums = [hashlib.sha256(v.tobytes()).hexdigest() for v in samples.values()]
            hashes.append(sums)
            dest = ROOT / f"{i:03}.npz"
            np.savez(dest, **samples)
            if (i + 1) % 30 == 0:
                print("views", i + 1, flush=True)
        reference = ROOT / "observations.json"
        if reference.exists():
            assert hashes == json.loads(reference.read_text())
        else:
            write(reference, hashes)
    finally:
        env.close()


def predict():
    import torch

    from brain_act.neural import EVENTS, text_input
    from reference_policy import load
    from training.kit_data import prepare
    from training.unseen_byte_attention import FRESH
    from training.unseen_six import prompts

    prepare()
    plan = protocol()
    hashes = json.loads((ROOT / "observations.json").read_text())
    net = load(WEIGHTS)
    labels = prompts()
    results = []
    with torch.inference_mode():
        for i, (label, n, slots, variant) in enumerate(plan["cases"]):
            word = labels[label].removeprefix("Собери ").removesuffix(".")
            phrase = FRESH[variant].format(word)
            cmd = text_input(phrase)
            with np.load(ROOT / f"{i:03}.npz") as f:
                inputs = [f[k] for k in ("top", "wrist", "q")]
            assert [hashlib.sha256(x.tobytes()).hexdigest() for x in inputs] == hashes[
                i
            ]
            top, wrist, q = map(torch.from_numpy, inputs)
            event, goal, raw, memory = net(
                cmd, top, wrist, q[None].float(), net.initial()
            )
            assert raw.shape == (1, 6) and raw.isfinite().all()
            # Evaluate the result only after both networks have returned.
            target, face = divmod(label, 6)
            truth = sorted(v % 4 for v in slots if v // 4 == target)
            assert len(truth) == n
            stop = EVENTS[int(event)] == "stop"
            inventory = memory[0][5][0, 6:]
            seen = torch.where(inventory[:4] > 0.5)[0].tolist()
            count = int(inventory[4:].argmax())
            kit = int(goal[0, 24:].argmax())
            fields = [int(a.argmax()) for a in goal[:, :22].split([4, 6, 4, 8], 1)]
            valid = (
                stop
                if not n
                else not stop
                and fields[0] in truth
                and fields[1:] == [face, 0, fields[0]]
            )
            ok = kit == target and valid and seen == truth and count == n
            results.append(
                {
                    "index": i,
                    "command": phrase,
                    "label": label,
                    "truth": truth,
                    "predicted": seen,
                    "count": count,
                    "kit": kit,
                    "goal": None if stop else fields,
                    "correct": ok,
                    "output": raw[0].tolist(),
                    "sensor_sha256": hashes[i],
                }
            )
            if (i + 1) % 30 == 0:
                print(
                    "kit",
                    target,
                    "passed",
                    sum(r["correct"] for r in results[-30:]),
                    flush=True,
                )
    kits = [
        sum(r["correct"] for r in results if r["label"] // 6 == k) for k in range(6)
    ]
    counts = [
        sum(r["correct"] for r in results if len(r["truth"]) == n) for n in range(5)
    ]
    false_move = sum(not r["truth"] and r["goal"] is not None for r in results)
    passed = sum(kits) >= 171 and min(kits) >= 27 and not false_move
    dest = ROOT / "results.json"
    assert not dest.exists()
    write(
        dest,
        {
            "seed": plan["seed"],
            "plan": checksum(PLAN),
            "kits": kits,
            "counts": counts,
            "false_move": false_move,
            "passed": passed,
            "trials": results,
        },
    )
    print(
        "kits",
        kits,
        "counts",
        counts,
        "total",
        sum(kits),
        "false move",
        false_move,
        "passed",
        passed,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("plan", "render", "check"))
    {"plan": prepare_plan, "render": render, "check": predict}[p.parse_args().task]()
