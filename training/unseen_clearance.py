"""U234. Learn an ACT pickup projection with more vertical clearance from demos.

The teacher and kinematics are only used to build supervision and measure errors.
No controller code, query selection or memory updates are changed here.
"""

import numpy as np
import torch

from evaluate import checksum
from training.float_teacher import Demonstrations
from training.kit_data import prepare
from training.unseen_approach import (
    RECORD,
    check,
    load_base,
    project,
    samples,
    solve,
    tool_pose,
)
from training.unseen_grip_data import DATA, MODELS
from training.unseen_miss_time import tracking

MODEL = MODELS / "u234.pt"


def keys():
    trace = np.load(RECORD, mmap_mode="r")
    section = trace[752 + 56 : 752 + 112]
    idx = section[:, 0].astype(int)
    assert len(set(idx)) == len(idx)
    # No row overlapping the open grasp or the next demonstration.
    assert (trace[np.isin(trace[:, 0], idx), 6] < 0).all()
    assert not np.isin(trace[2200:, 0], idx).any()
    return torch.tensor(idx)


def supervise(act):
    ids = keys()
    x, _ = samples(act, 7236918, 3072)
    teacher = Demonstrations()
    w = act.decoder.queries.weight
    q = project(x, w, ids)
    lift = np.zeros((1, len(ids), 3))
    ramp = np.interp(np.arange(len(ids)) + 56, [55, 74, 89, 112], [0.0, 1.0, 1.0, 0.0])
    lift[0, :, 2] = 0.020 * ramp**2 * (3 - 2 * ramp)
    old = teacher.move(q, np.zeros_like(lift))
    delta = teacher.move(q, lift) - old
    mask = (np.abs(old - q[:, :, :5]).max((1, 2)) < 0.001) & (
        np.abs(delta).max((1, 2)) < 0.42
    )
    print("reachable", int(mask.sum()), "total", len(mask), flush=True)
    assert mask.mean() > 0.90
    return x[mask], torch.tensor(delta[mask]), ids


def validation(act, w, ids):
    x, _ = samples(act, 420951, 1024)
    env = tracking()
    indexes = ids[[18, 25, 33]]
    q = [project(x, weight, indexes) for weight in (act.decoder.queries.weight, w)]
    checks = []
    observed = []
    for i, t in enumerate([74, 81, 89]):
        tips = np.stack([tool_pose(env, v[:, i])[:, :3] for v in q])
        change = (tips[1] - tips[0]) * 1000
        xy = np.linalg.norm(change[:, :2], axis=1)
        z = change[:, 2]
        good = (z >= 17) & (z <= 23) & (xy <= 2)
        print(
            "probe",
            t,
            "good",
            int(good.sum()),
            "of",
            len(good),
            "z p05/50/95",
            np.quantile(z, [0.05, 0.5, 0.95]),
            "xy p95",
            np.quantile(xy, 0.95),
            flush=True,
        )
        checks.append(good.mean() >= 0.95)
        observed.append(tips)
    return all(checks), np.stack(observed)


@torch.inference_mode()
def run():
    prepare()
    assert not MODEL.exists()
    act = load_base()
    batch = supervise(act)
    w = solve(act.decoder.queries.weight, batch)
    check(act.decoder.queries.weight, w, batch[-1])
    ok, positions = validation(act, w, batch[-1])
    torch.save(batch, DATA / "u234.pt")
    np.save(DATA / "u234-eval.npy", positions)
    if ok:
        torch.save(w, MODEL)
        print("trained", checksum(MODEL))
    print("passed", ok, flush=True)


if __name__ == "__main__":
    run()
