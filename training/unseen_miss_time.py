"""Measure movement relative to observed grasp commands on immutable audit traces."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from sim import JOINTS, SCENE_PATH
from training.unseen_damage import audit


def tracking():
    """Only the transforms of arm.xml are necessary for the recorded q."""
    tree = ET.parse(SCENE_PATH.parent / "assets/so101/arm.xml")
    doc = ET.fromstring(
        '<mujoco><compiler angle="radian" autolimits="true"/><worldbody/></mujoco>'
    )
    base = tree.find('.//body[@name="base"]')
    doc.find("worldbody").append(base)
    for body in list(doc.iter("body")):
        body.attrib.pop("childclass", None)
        for obj in list(body):
            if (
                obj.tag in ("body", "joint", "inertial")
                or obj.get("name") == "gripperframe"
            ):
                obj.attrib.pop("class", None)
            else:
                body.remove(obj)
    model = mujoco.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    assert model.nq == 6 and tuple(model.joint(i).name for i in range(6)) == JOINTS
    return SimpleNamespace(model=model, data=mujoco.MjData(model))


def timing(env, number):
    (folder,) = Path("outputs/unseen", f"u{number}").glob("acceptance-*")
    trials = json.loads((folder / "results.json").read_text())["trials"]
    rows = list(audit(folder))
    for trial in trials:
        i = trial["index"]
        with np.load(folder / f"{i:02}.npz") as r:
            order = np.argsort([c["part"] for c in trial["cards"]])
            q = r["qpos"]
            p = q[:, 6:].reshape(-1, 4, 7)[:, order, :2] * 1000
            grip = r["action"][:, -1]
        seen = set()
        for row in rows:
            if row["i"] != i or row["part"] in seen:
                continue
            start = row["step"]
            end = start + row["span"]
            who = row["part"]
            seen.add(who)
            if end == trial["steps"] and not trial["stopped"]:
                continue
            pos = p[start, who]
            radius = np.linalg.norm(pos)
            stop = min(end, start + 220)
            window = grip[start:stop]
            opened = np.flatnonzero(window[54:] > 0.4) + 54
            closed = np.flatnonzero(window < 0.35)
            closed = closed[closed > (opened[0] if len(opened) else len(window))]
            shut = closed[0] if len(closed) else len(window)
            moved = np.flatnonzero(
                np.linalg.norm(p[start : stop + 1, who] - pos, axis=1) > 0.25
            )
            t = moved[0] if len(moved) else len(window) + 1
            env.data.qpos[:] = q[start + min(t - 1, shut), :6]
            mujoco.mj_forward(env.model, env.data)
            hand = env.data.site("gripperframe")
            z = hand.xpos[2] * 1000
            rel = hand.xmat.reshape(3, 3).T @ (np.array([*pos, 20]) - hand.xpos * 1000)
            missed = row["lift"] is None
            if missed:
                print(
                    number,
                    i,
                    who,
                    "move",
                    int(t) if len(moved) else "-",
                    "close",
                    int(shut) if len(closed) else "-",
                    "z",
                    round(z, 1),
                    "rel",
                    rel.round(2),
                )
            yield [radius >= 255, missed, t <= shut, len(closed) > 0, z]


if __name__ == "__main__":
    env = tracking()
    data = np.array(
        [r for k in (45, 61, 81, 104, 140, 106, 142) for r in timing(env, k)]
    )
    edge, miss, early, shut = data[:, :4].T.astype(bool)
    assert len(data) == 271 and miss.sum() == 18 and (edge & miss).sum() == 11
    for name, g in [
        ("far misses", edge & miss),
        ("far lifted", edge & ~miss),
        ("remaining misses", ~edge & miss),
        ("remaining lifted", ~edge & ~miss),
    ]:
        print(
            name,
            g.sum(),
            "early",
            early[g].sum(),
            "closed",
            shut[g].sum(),
            "z",
            np.round(np.percentile(data[g, -1], [5, 50, 95]), 2),
        )
    print(
        "passed",
        early[edge & miss].sum() >= 8
        and early[edge & miss].mean() > 2 * early[edge & ~miss].mean(),
    )
