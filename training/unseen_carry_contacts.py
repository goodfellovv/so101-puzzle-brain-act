"""U232. Off-policy physics replay to isolate early contact with other objects."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from floating_scene import remove_tape
from pixel_layout import sample, set_cubes
from pixel_render import compact
from sim import CUBES, FRAME_DURATION, JOINTS, SCENE_PATH, Sim


class Replay(Sim):
    """Same kinematics, inertial and collision parameters. No renderer or decals."""

    def __init__(self):
        source = SCENE_PATH.parent
        xml = ET.parse(SCENE_PATH)
        for t in xml.find("asset").findall("texture"):
            if t.get("file"):
                t.attrib.pop("file")
                t.attrib.pop("vflip", None)
                t.attrib.update(builtin="flat", width="16", height="16")
        with TemporaryDirectory() as path:
            local = Path(path)
            (local / "assets").symlink_to((source / "assets").resolve())
            xml.write(local / "scene.xml", encoding="utf-8")
            self.model = mujoco.MjModel.from_xml_path(
                str(local / "scene.xml"), assets=compact()
            )
        self.data = mujoco.MjData(self.model)
        self._renderer = None
        self._actuators = [self.model.actuator(name).id for name in JOINTS]
        self._joint_qpos = [self.model.joint(name).qposadr[0] for name in JOINTS]
        remove_tape(self)


def initialize(env, seed, i):
    env.reset("scatter_0")
    pos, faces, yaw = sample(seed, i)
    set_cubes(env, pos, faces, yaw)
    for name in CUBES:
        env.data.joint(name + "_free").qpos[2] = 0.01994
    mujoco.mj_forward(env.model, env.data)


def substep_contacts(env, action):
    m, d = env.model, env.data
    d.ctrl[env._actuators] = action
    dt = m.opt.timestep
    end = d.time + FRAME_DURATION
    try:
        for i in range(int(FRAME_DURATION / dt) + 1):
            if i == int(FRAME_DURATION / dt):
                if d.time >= end:
                    break
                m.opt.timestep = end - d.time
            mujoco.mj_step(m, d)
            pairs = m.geom_bodyid[d.contact.geom]
            yield from pairs[pairs.all(1)]
    finally:
        m.opt.timestep = dt
    mujoco.mj_forward(m, d)


def frame_contacts(env, action):
    env.step(action, render=False, telemetry=False)
    yield from env.model.geom_bodyid[env.data.contact.geom]


def measure(env, original, k, contact_trace):
    folder = Path("outputs/unseen/u220")
    path = folder / f"{k:02}-u205.npz"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == original["trace_sha256"]
    with np.load(path) as data:
        obs = data["obs"]
    target = original["ids"].index(original["goal"])
    foreign = [i for i in range(4) if i != target]
    addresses = [env.model.body(c).id for c in CUBES]
    m, d = env.model, env.data
    xyz = [d.xpos[addresses].copy()]
    events = {i: [] for i in foreign}
    for t, row in enumerate(obs, 1):
        np.testing.assert_array_equal(d.qpos[:6].astype(np.float32), row[:6])
        for bodies in contact_trace(env, row[12:18]):
            if not all(bodies):
                continue
            for i in foreign:
                if addresses[i] in bodies:
                    other = bodies[1] if bodies[0] == addresses[i] else bodies[0]
                    item = t, m.body(other).name
                    if not events[i] or events[i][-1] != item:
                        events[i].append(item)
        xyz.append(d.xpos[addresses].copy())
    positions = np.array(xyz) * 1000
    diff = np.linalg.norm(positions - positions[0], axis=2)
    np.testing.assert_allclose(
        diff[-1, foreign], original["foreign_shift_mm"], atol=1.0e-6
    )
    np.testing.assert_allclose(
        positions.max(0)[:, 2], original["height_mm"], atol=1.0e-6
    )
    for j in foreign:
        if diff[-1, j] <= 2 and positions[:, j, 2].max() - positions[0, j, 2] < 5:
            continue
        moved = int(np.flatnonzero(diff[:, j] > 0.5)[0])
        nearby = {body for tick, body in events[j] if abs(tick - moved) <= 3}
        height = positions[moved, target, 2]
        print(
            k,
            j,
            "initial",
            positions[0, j, :2].round(1),
            "first",
            events[j][:2],
            "movement",
            moved,
            "held xyz",
            positions[moved, target].round(1),
            "contacts",
            sorted(nearby),
            flush=True,
        )
        yield bool(
            height > 42
            and nearby.intersection({CUBES[target], "moving_jaw_so101_v1", "gripper"})
        )


if __name__ == "__main__":
    import sys

    detailed = "--substeps" in sys.argv
    trace = substep_contacts if detailed else frame_contacts
    env = Replay()
    hits = []
    try:
        log = json.loads(Path("experiments/unseen/u220/summary.json").read_text())
        for k, r in enumerate(log["trials"]):
            initialize(env, log["seed"], k)
            candidate = r["results"][0]
            fn = trace if not candidate["untouched"] else frame_contacts
            matched = list(measure(env, candidate, k, fn))
            if k == 3:
                third = any(matched)
            hits.extend(matched)
    finally:
        env.close()
    assert len(hits) == 5
    print(
        "contact in transit",
        sum(hits),
        "of",
        len(hits),
        "passed",
        sum(hits) >= 3 and (not detailed or third),
    )
