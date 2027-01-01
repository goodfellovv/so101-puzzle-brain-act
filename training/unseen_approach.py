"""U214. Offline teacher supervision for a subset of the low-rank ACT projection.

All coordinates and forward/inverse kinematics here are for training only.
The resulting module is the same direct joint decoder as in the original policy.
"""

from pathlib import Path

import mujoco
import numpy as np
import torch

from evaluate import checksum
from pixel_layout import sample
from reference_policy import build
from training.float_teacher import Demonstrations
from training.kit_data import prepare
from training.neural_priority import SITES
from training.unseen_disengagement import PRINT, net_state
from training.unseen_grip_data import DATA, MODELS
from training.unseen_miss_time import tracking

MODEL = MODELS / "u214.pt"
RECORD = Path("data/closed/attention.npy")


def load_base():
    return build(net_state(PRINT, "u205-package")).act


def latent(act, xy, yaw, seed):
    """Distillation probes from the existing supervision convention of U92."""
    rng = np.random.default_rng([seed, 81])
    n = len(xy)
    p = torch.tensor(xy).float()
    ix = torch.cdist(p, SITES).argmin(1)[:, None]
    offset = (p - SITES[ix[:, 0]]) / 0.008
    h = torch.cat(
        [
            torch.ones(n, 1),
            offset,
            torch.from_numpy(np.stack([np.cos(4 * yaw), np.sin(4 * yaw)], 1)).float(),
        ],
        1,
    )
    hot = torch.eye(4)[rng.integers(4, size=n)]
    mode, z, codes = act.readout(torch.ones(n, 4, 1), ix, h[:, None], hot)
    intent = torch.eye(24)[rng.integers(24, size=n)]
    z, _ = act.strategy(
        hot, torch.zeros_like(hot), torch.zeros(n, 6), mode, z, codes, intent, hot
    )
    x = act.condition(
        torch.eye(10)[1:2].expand(n, -1),
        torch.eye(10)[:1].expand(n, -1),
        torch.zeros(n, 6),
        mode,
        z,
        torch.zeros(n, 1),
        torch.zeros(n, 2),
        hot,
    )
    return x, mode


def samples(act, seed, n):
    scenes = [sample(seed, i) for i in range(n // 4)]
    xy = np.concatenate([s[0] for s in scenes])
    yaw = np.concatenate([s[2] for s in scenes])
    xs = []
    ms = []
    for i in range(0, n, 128):
        x, m = latent(act, xy[i : i + 128], yaw[i : i + 128], seed + i)
        xs.append(x)
        ms.append(m)
    counts = torch.cat(ms).sum(0)
    print("sample", seed, n, "modes", counts.tolist(), flush=True)
    assert (counts > 0).all()
    return torch.cat(xs), xy


def tool_pose(env, cmd):
    poses = []
    for row in cmd:
        env.data.qpos[:] = row
        mujoco.mj_forward(env.model, env.data)
        frame = env.data.site("gripperframe")
        axis = frame.xmat.reshape(3, 3)[:2, 2]
        poses.append([*frame.xpos, *(axis / np.linalg.norm(axis))])
    return np.array(poses)


def keys():
    trace = np.load(RECORD, mmap_mode="r")
    section = trace[752 : 752 + 48]
    ids = section[20:, 0].astype(int)
    assert len(set(ids)) == len(ids) and (section[:, 6] > 0.4).all()
    assert trace[752 + 49, 6] < 0
    return torch.tensor(ids)


def project(x, weight, ids):
    q = weight.reshape(-1, 6, weight.size(1))[ids].flatten(0, 1)
    return (x @ q.T).view(len(x), -1, 6).double().numpy()


def supervise(model, env, act):
    x, xy = samples(act, 7864389, 3072)
    ids = keys()
    original = act.decoder.queries.weight
    q = project(x, original, ids)
    pos = tool_pose(env, q[:, -1])
    direction = pos[:, 3:]
    margin = ((xy - pos[:, :2]) * direction).sum(1)
    delta = direction * np.clip(margin[:, None] - 0.003, -0.006, 0.002)
    profile = np.interp(np.arange(len(ids)), [0, 12, 23, 27], [0, 1, 1, 0.6])
    no_change = model.move(q, np.zeros((len(q), 1, 2)))
    shifted = model.move(q, delta[:, None] * profile[None, :, None])
    targets = shifted - no_change
    good = (np.abs(no_change - q[:, :, :5]).max((1, 2)) < 0.001) & (
        np.abs(targets).max((1, 2)) < 0.2
    )
    print("reachable samples", int(good.sum()), "of", len(x), flush=True)
    assert good.mean() > 0.93
    return x[good], torch.tensor(targets[good]), ids


def solve(original, batch):
    x, targets, ids = batch
    x = x.double()
    proj = torch.linalg.solve(
        x.T @ x + torch.eye(x.size(1), dtype=torch.float64) * 0.0001,
        x.T @ targets.flatten(1),
    )
    w = original.clone().view(-1, 6, x.size(1))
    w[ids, :5] += proj.T.reshape(len(ids), 5, x.size(1)).float()
    return w.flatten(0, 1)


def check(original, trained, ids):
    touched = (original != trained).any(1).reshape(-1, 6)
    assert not touched[:, 5].any()
    assert (
        touched.any()
        and not touched[~torch.isin(torch.arange(len(touched)), ids)].any()
    )
    print("active keys", int(touched.any(1).sum()), "only 5-axis approach", flush=True)


def evaluate(act, env, w, ids):
    x, xy = samples(act, 5284153, 1024)
    q = [project(x, m, ids) for m in [act.decoder.queries.weight, w]]
    observed = []
    ok = True
    for t in (15, 20, 23, 26):
        traces = np.stack([tool_pose(env, v[:, t]) for v in q])
        distance = ((xy[None] - traces[:, :, :2]) * traces[:, :, 3:]).sum(-1) * 1000
        err = (distance < -2).sum(1)
        high = (distance > 8).sum(1)
        height = np.abs(traces[0, :, 2] - traces[1, :, 2]) * 1000
        h95 = np.quantile(height, 0.95)
        print(
            "probe",
            t + 20,
            "below",
            err,
            "above",
            high,
            "p95 z",
            h95,
            "p50 mm",
            np.median(distance, axis=1),
            flush=True,
        )
        if t in (20, 23):
            ok &= bool(err[0] > 0 and 2 * err[1] <= err[0] and high[1] <= high[0] + 10)
        ok &= bool(h95 <= 1.0)
        observed.append(traces)
    return ok, (xy, np.stack(observed))


@torch.inference_mode()
def run():
    prepare()
    assert not MODEL.exists()
    env = tracking()
    act = load_base()
    teacher = Demonstrations()
    batch = supervise(teacher, env, act)
    w = solve(act.decoder.queries.weight, batch)
    check(act.decoder.queries.weight, w, batch[-1])
    ok, obs = evaluate(act, env, w, batch[-1])
    torch.save(batch, DATA / "u214.pt")
    np.savez(DATA / "u214-eval.npz", xy=obs[0], obs=obs[1])
    if ok:
        torch.save(w, MODEL)
        print("saved", checksum(MODEL))
    print("passed", ok, flush=True)


if __name__ == "__main__":
    run()
