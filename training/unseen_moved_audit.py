"""U268. Reintegrate U256, then compare the guarded controller on all sensor records."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import SETTLE_TICKS, checksum
from training.unseen_moved_scene import FIRST, SEED, change_scene

SOURCE = Path("outputs/unseen/u256")
TEMP = Path("outputs/unseen/u268")


def prints():
    from training.trio_sources import art

    TEMP.mkdir(parents=True, exist_ok=True)
    for j in range(4):
        values = np.stack([art(FIRST + j, f, 128) for f in range(6)])
        np.save(TEMP / f"tiles-{j}.npy", values)


def make(j):
    import mujoco

    from floating_scene import remove_tape
    from pixel_render import PixelSim
    from sim import CUBES, SCENE_PATH

    tree = ET.parse(SCENE_PATH)
    for t in tree.find("asset").findall("texture"):
        if t.get("file"):
            t.attrib.pop("file")
            t.attrib.pop("vflip", None)
            t.attrib.update(builtin="flat", width="128", height="128")
    with TemporaryDirectory() as d:
        local = Path(d)
        (local / "assets").symlink_to((SCENE_PATH.parent / "assets").resolve())
        tree.write(local / "scene.xml", encoding="utf-8")
        env = PixelSim(path=local / "scene.xml")
    remove_tape(env)
    env._renderer.close()
    model = env.model
    tiles = np.load(TEMP / f"tiles-{j}.npy")
    for f in range(6):
        for i, k in enumerate(CUBES):
            material = model.geom_matid[model.geom(f"{k}_face_{f}").id]
            tid = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
            adr, n = model.tex_adr[tid], model.tex_nchannel[tid]
            tex = model.tex_data[adr : adr + 128 * 128 * n].reshape(128, 128, n)
            tex[:, :, :3] = tiles[f, i]
    env._renderer = mujoco.Renderer(model, height=240, width=320)
    return env


def data(i):
    row = json.loads((SOURCE / "summary.json").read_text())["trials"][i]
    path = SOURCE / f"{i:02}.npz"
    assert row["i"] == i and row["seed"] == SEED and row["art"] == FIRST + i // 3
    assert checksum(path) == row["sha256"]
    with np.load(path) as z:
        return row, z["poses"], z["records"], z["sha256"], z["final"]


def physics(env, rig, i):
    import mujoco

    from pixel_layout import layout

    row, poses, records, sha, final = data(i)
    dest = TEMP / f"{i:02}.rgb"
    if dest.exists():
        assert dest.stat().st_size == len(records) * 2 * 240 * 320 * 3
        return
    layout(env, SEED, i, None)
    rig.vary(SEED, i)
    bounds = env.model.actuator_ctrlrange[env._actuators].T
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        for t, (pos, obs) in enumerate(zip(poses, records, strict=True)):
            if t == 1:
                change_scene(env, i, row["cell"], np.array(row["site"]), i % 6)
            np.testing.assert_array_equal(env.data.qpos, pos)
            rgb = env.frames(["top", "wrist"])
            for index, camera in enumerate(("top", "wrist")):
                image = rgb[camera].tobytes()
                assert hashlib.sha256(image).hexdigest() == sha[t, index], (
                    i,
                    t,
                    camera,
                )
                stream.write(image)
            np.testing.assert_array_equal(pos[:6].astype(np.float32), obs[:6])
            np.testing.assert_array_equal(np.clip(obs[6:12], *bounds), obs[12:18])
            if not (row["stop"] and t == len(records) - 1):
                env.step(obs[12:18].copy(), render=False, telemetry=False)
    for _ in range(SETTLE_TICKS):
        env.advance(telemetry=False)
    mujoco.mj_forward(env.model, env.data)
    np.testing.assert_array_equal(final, env.data.qpos)
    tmp.rename(dest)
    print("verified physics", i, len(records), "hashes", 2 * len(records), flush=True)


def check(net, i):
    import torch

    from brain_act.neural import text_input

    row, poses, records, sha, _ = data(i)
    cmd = text_input(row["text"])
    state = net.initial()
    with (TEMP / f"{i:02}.rgb").open("rb") as stream, torch.inference_mode():
        for t, (pos, obs) in enumerate(zip(poses, records, strict=True)):
            top, wrist = [
                torch.frombuffer(
                    bytearray(stream.read(240 * 320 * 3)), dtype=torch.uint8
                ).reshape(240, 320, 3)
                for _ in range(2)
            ]
            for index, img in enumerate((top, wrist)):
                assert (
                    hashlib.sha256(img.numpy().tobytes()).hexdigest() == sha[t, index]
                )
            q = torch.tensor(pos[:6], dtype=torch.float32)[None]
            event, goal, raw, state = net(cmd, top, wrist, q, state)
            active = int(state[1][3][0, net.act.base_width])
            if not (
                int(event) == obs[18]
                and active == obs[19]
                and np.array_equal(goal[0].numpy(), obs[20:])
                and np.array_equal(raw[0].numpy(), obs[6:12])
            ):
                print("difference", i, t, active, obs[19], "passed False", flush=True)
                return False
    print("verified networks", i, len(records), flush=True)
    return True


def run(stage, j):
    from training.closed_mount import RandomMount

    if stage == "physics":
        env = make(j)
        try:
            rig = RandomMount(env)
            for i in range(3 * j, 3 * j + 3):
                physics(env, rig, i)
        finally:
            env.close()
    else:
        from training.kit_data import prepare
        from training.unseen_fruit_guard import guarded
        from training.unseen_moved_square import MODELS, WEIGHTS, policy

        prepare()
        for name, value in WEIGHTS.items():
            assert checksum(MODELS / f"{name}.pt") == value
        net = policy(FIRST + j)
        net.act.visual = guarded()
        same = all(check(net, i) for i in range(3 * j, 3 * j + 3))
        print("group", j, "passed", same, flush=True)
        if not same:
            raise SystemExit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prints", "physics", "networks"])
    p.add_argument("group", nargs="?", type=int, choices=range(4))
    a = p.parse_args()
    if a.stage == "prints":
        prints()
    else:
        run(a.stage, a.group)
