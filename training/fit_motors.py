"""Imitation curriculum. Physics, IK and archive access are confined to training."""

from pathlib import Path

import numpy as np

from brain_act.chunks import decode, expand
from expert.expert import CLOSED, DOWN, STAGING, AssemblyExpert, down_rotation, smooth
from sim import Sim
from task import Goal


def regress(x, y, reg=1e-6):
    X = expand(x)
    w = np.linalg.solve(
        X.T @ X + np.eye(X.shape[1]) * reg, X.T @ np.reshape(y, (len(x), -1))
    )
    return w.reshape(len(w), -1, 6).astype("f")


def joint_labels(start, *moves):
    y = []
    for end, n in moves:
        a = start + np.array(list(smooth(n)))[:, None] * (end - start)
        a[:, 5] = end[5]
        y.extend(a)
        start = end
    return np.array(y)


def pick_label(e, xy, yaw, h, far, jaw=0.49, offset=0.0012, height=0.008):
    head = yaw + h * DOWN
    pitch = DOWN - (0.065 if far else 0)
    pick = np.r_[xy, 0.01994] - down_rotation(head) @ np.array([height, 0, offset])
    grip = e.ik(pick, head, jaw, pitch)
    if grip is None:
        return
    above = pick.copy()
    above[2] = 0.061 if far else 0.057
    hover = e.ik(above, head, jaw, DOWN - (0.20 if far else 0))
    if hover is None:
        return
    stage = e.ik(STAGING, None, CLOSED, roll=grip[4])
    if stage is None:
        return
    close = grip.copy()
    close[5] = CLOSED
    lift = hover.copy()
    lift[5] = CLOSED
    carry = stage.copy()
    carry[0] = hover[0]
    return joint_labels(
        e.home,
        (hover, 30),
        (grip, 18),
        (grip, 5),
        (close, 16),
        (lift, 22),
        (carry, 21),
        (stage, 24),
        (stage, 15),
    )


def fit_pick(s, **kwargs):
    cache = Path("data/grips")
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(59114)
    centers = []
    heads = []
    weights = []
    for k in range(4):
        s.reset(f"scatter_{k}")
        for c in range(4):
            e = AssemblyExpert(s, Goal(c, 0, 0, c))
            xy = e.cube.xpos[:2].copy()
            far = np.linalg.norm(xy - [0.04, 0]) > 0.22
            h = -1 if xy[0] < 0.16 else 0
            samples = rng.uniform(-1, 1, (110, 3))
            coords = []
            labels = []
            for x in samples:
                a = pick_label(e, xy + 0.0085 * x[:2], 0.145 * x[2], h, far, **kwargs)
                if a is not None:
                    coords.append(x)
                    labels.append(a)
            print("fit", k, c, far, h, len(coords))
            if len(coords) < 25:
                raise ArithmeticError("too few reachable examples")
            np.savez_compressed(cache / f"{4 * k + c:02d}.npz", x=coords, y=labels)
            weights.append(regress(coords, labels))
            centers.append(xy)
            heads.append(h)
    return {"pick": weights, "centers": centers, "heads": heads}


def test_pick(s, w, count=8, seed=81902):
    from expert.kinematics import has_grasp
    from sim import CUBES
    from task import prepare_cube

    rng = np.random.default_rng(seed)
    wins = 0
    for m in range(16):
        k, c = divmod(m, 4)
        offsets = []
        for j in range(count):
            s.reset(f"scatter_{k}")
            xy = w["centers"][m] + rng.uniform(-0.008, 0.008, 2)
            yaw = rng.uniform(-0.14, 0.14)
            cube = s.data.body(CUBES[c])
            s.data.joint(CUBES[c] + "_free").qpos[:2] = xy
            assert prepare_cube(s, cube, 0, yaw)
            other = [s.data.body(n).xpos for n in CUBES if n != cube.name]
            start = np.array(other)
            x = np.r_[(xy - w["centers"][m]) / 0.0085, yaw / 0.145]
            a = decode(w["pick"][m], x)
            for u in a:
                s.step(u, render=False)
            site = s.data.site("gripperframe")
            R = site.xmat.reshape(3, 3)[:, [2, 1, 0]] * [1, 1, -1]
            d = (cube.xpos - site.xpos) @ R * 1000
            rot = R.T @ cube.xmat.reshape(3, 3)
            drift = np.max(np.linalg.norm(other - start, axis=1)) * 1000
            ok = has_grasp(s, cube) and cube.xpos[2] > 0.05 and drift < 0.5
            if ok:
                offsets.append(np.r_[d, rot[:, 2]])
                wins += 1
            else:
                print("miss", m, j, xy, yaw, cube.xpos, drift)
        if offsets:
            print(
                "stat",
                m,
                len(offsets),
                np.mean(offsets, 0).round(3),
                np.std(offsets, 0).round(3),
            )
    print("pick", wins, "/", count * 16)


if __name__ == "__main__":
    s = Sim(render=False)
    w = fit_pick(s)
    np.savez("checkpoints/M02.npz", **w)
    test_pick(s, w)
    s.close()
