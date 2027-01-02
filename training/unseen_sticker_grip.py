"""U336. Test the ACT's wrist readout for printed sides hidden by the grasp."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from sim import CUBES, FACE_NORMALS, FACE_RIGHT
from training.unseen_stickers import KIT, OUT, plates, protocol

BASE = Path("outputs/unseen/u336")
POSES = Path("experiments/unseen/u336/held.json")


def save():
    if POSES.exists():
        raise FileExistsError(POSES)
    p = protocol()
    rng = np.random.default_rng([p["seed"], 336])
    samples = []
    with np.load("data/D048.npz") as z:
        for i in range(4):
            j = int(rng.choice(np.flatnonzero(z["meta"][:, 0] % 4 == i)))
            samples.append(
                {"source": j, "block": i, "qpos": z["states"][j, 1:35].tolist()}
            )
    POSES.parent.mkdir(parents=True, exist_ok=True)
    write(POSES, {"source": checksum(Path("data/D048.npz")), "samples": samples})


def axes():
    basis = np.stack(
        [FACE_RIGHT, np.cross(FACE_NORMALS, FACE_RIGHT), FACE_NORMALS], axis=-1
    )
    right = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    up = np.roll(right, -1, axis=0)
    rotation = np.stack([right, up, np.cross(right, up)], axis=2)
    modes = np.stack([r @ b.T for b in basis for r in rotation])
    return basis, rotation, modes


def targets(layout, code):
    """Grade using the physical orientation of the requested print in the hand."""
    basis, rotation, modes = axes()
    expected = []
    for pic in range(6):
        (label,) = ((j, part, k) for j, (p, part, k) in enumerate(layout) if p == pic)
        side, quad, turn = label
        physical = modes[code] @ basis[side] @ rotation[turn]
        (answer,) = np.flatnonzero(
            (modes @ basis[pic] == physical).all(axis=(1, 2))
        ).tolist()
        expected.append([quad, pic, answer])
    return expected


def render():
    import mujoco

    from training.closed_mount import RandomMount
    from training.unseen_motion_clips import make

    BASE.mkdir(parents=True, exist_ok=True)
    p = protocol()
    _, _, modes = axes()
    env = make(plates(KIT, p["layout"]))
    poses = json.loads(POSES.read_text())
    rows = []
    try:
        rig = RandomMount(env)
        for i, pose in enumerate(poses["samples"]):
            assert pose["block"] == i
            rng = np.random.default_rng([p["seed"], 336, i])
            for code in range(24):
                ix = len(rows)
                env.reset("scatter_0")
                rig.vary(p["seed"], ix + 11000, shifted=True)
                first = env.frames(["wrist"])["wrist"]
                env.data.qpos[:] = pose["qpos"]
                mujoco.mj_forward(env.model, env.data)
                tip = env.data.site("gripperframe")
                hand = tip.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
                cube = env.data.body(CUBES[i]).xmat.reshape(3, 3)
                offset = hand.T @ cube
                axes_local = np.rint(offset)
                assert np.allclose(offset, axes_local, atol=0.25)
                grip = cube @ axes_local.T
                joint = env.data.joint(CUBES[i] + "_free")
                joint.qpos[:3] += grip[:, 1] * rng.uniform(-0.002, 0.002)
                mujoco.mju_mat2Quat(joint.qpos[3:], (grip @ modes[code]).ravel())
                mujoco.mj_forward(env.model, env.data)
                raw = env.frames(["wrist"])["wrist"]
                q = env.data.qpos[env._joint_qpos]
                np.savez(BASE / f"{ix:02}.npz", first=first, raw=raw, q=q)
                rows.append(
                    {
                        "index": ix,
                        "block": i,
                        "mode": code,
                        "hash": hashlib.sha256(
                            first.tobytes() + raw.tobytes() + q.tobytes()
                        ).hexdigest(),
                        "targets": targets(p["layout"][i], code),
                    }
                )
    finally:
        env.close()
    assert len(rows) == 96 and len({t["hash"] for t in rows}) == 96
    write(BASE / "plan.json", rows)
    print("verified scenes", len(rows), flush=True)


def check(*, checkpoint=OUT, slot=2, destination=BASE / "results.json", compare=True):
    import torch

    from training.kit_data import prepare
    from training.unseen_stickers import network

    prepare()
    p = protocol()
    records = json.loads((BASE / "plan.json").read_text())
    totals = {}
    sample = []

    def capture(_, args):
        sample.append(int(args[0][:, 6:].argmax(1)))

    def camera(x):
        return torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255

    with torch.inference_mode():
        for key in ["control", "registered"] if compare else ["registered"]:
            net = network(
                torch.load(checkpoint, weights_only=True, mmap=True),
                key == "registered",
            )
            core = net.act.act.core if key == "registered" else net.act.core
            handle = core.contact.intent.register_forward_pre_hook(capture)
            total = 0
            try:
                for r in records:
                    assert r["targets"] == targets(p["layout"][r["block"]], r["mode"])
                    with np.load(BASE / f"{r['index']:02}.npz") as z:
                        first, raw, q = (z[k] for k in ("first", "raw", "q"))
                    assert (
                        hashlib.sha256(
                            first.tobytes() + raw.tobytes() + q.tobytes()
                        ).hexdigest()
                        == r["hash"]
                    )
                    _, _, optics = core.adapt.grid(camera(first), core.adapt.initial())
                    memory = net.act.initial()
                    state = memory[:-2] + (optics, memory[-1])
                    sample.clear()
                    for quad, pic, expected in r["targets"]:
                        goal = torch.zeros((1, 24 + len(core.memory)))
                        goal[0, [quad, 4 + pic, 10, 14 + quad, 24 + slot]] = 1
                        goal[0, 22:24] = torch.tensor([0.188, 0.086])
                        u, _ = net.act(
                            camera(raw), torch.from_numpy(q).float()[None], goal, state
                        )
                        assert torch.isfinite(u).all()
                        total += sample[-1] == expected
                    assert len(sample) == 6
                    r[key] = sample.copy()
                totals[key] = total
                print(key, total, "of", len(records) * 6, flush=True)
            finally:
                handle.remove()
                del core, net
    totals["total"] = len(records) * 6
    totals["passed"] = totals["registered"] >= 576 * 0.95 and (
        not compare or totals["registered"] - totals["control"] >= 288
    )
    write(
        destination,
        {
            "summary": totals,
            "weights": checksum(checkpoint),
            "poses": checksum(POSES),
            "trials": records,
        },
    )
    print(totals, flush=True)


if __name__ == "__main__":
    jobs = {"save": save, "render": render, "check": check}
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=list(jobs))
    jobs[p.parse_args().job]()
