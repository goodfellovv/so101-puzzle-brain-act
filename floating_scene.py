"""Simulation and assessment only. No controller imports this module."""

import numpy as np

from sim import CELL_CENTERS, CUBES, POSITION_TOLERANCE, YAW_TOLERANCE
from task import GOALS, face_yaw, on_table, top_face, upright, yaw_error


def remove_tape(env):
    m = env.model
    mat = m.material("blue_tape")
    which = m.geom_matid == mat.id
    assert (
        which.sum() == 4
        and not m.geom_contype[which].any()
        and not m.geom_conaffinity[which].any()
    )
    m.mat_rgba[mat.id, 3] = 0


def score_at(env, fruit, center):
    """Measure the four actual cells about the original prediction, never recenter."""
    xy = np.asarray(center, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Invalid site")
    cells = []
    for (cube, face, yaw), offset in zip(GOALS[fruit], CELL_CENTERS, strict=True):
        body = env.data.body(CUBES[cube])
        err = np.linalg.norm(body.xpos[:2] - xy - offset)
        angle = yaw_error(face_yaw(body, face), yaw)
        supported = on_table(env, body)
        ok = (
            err <= POSITION_TOLERANCE
            and angle <= YAW_TOLERANCE
            and upright(body, face)
            and supported
        )
        cells.append(
            {
                "success": bool(ok),
                "face_up": int(top_face(body)),
                "center_error_mm": float(err * 1000),
                "yaw_error_deg": float(np.rad2deg(angle)),
                "supported": bool(supported),
            }
        )
    arm = env.model.body("base").id
    boxes = {env.model.body(n).id for n in CUBES}
    roots = env.model.body_rootid[env.model.geom_bodyid]
    clear = all(
        not ((a == arm and b in boxes) or (b == arm and a in boxes))
        for a, b in (roots[c.geom] for c in env.data.contact)
    )
    tip = env.data.site("gripperframe").xpos
    clear = bool(clear and tip[2] >= 0.09 and np.linalg.norm(tip[:2] - xy) >= 0.10)
    assembled = all(c["success"] for c in cells)
    return {
        "cells": cells,
        "sim_success": assembled,
        "withdrawn": clear,
        "success": assembled and clear,
    }


def coverage(rows):
    centers = np.array([r["site"] for r in rows if r["success"]]).reshape(-1, 2)
    span = np.ptp(centers, axis=0) * 1000 if len(centers) else np.zeros(2)
    return {
        "successful_span_mm": span.tolist(),
        "unique_sites_mm": len(np.unique(np.round(centers * 1000), axis=0)),
    }
