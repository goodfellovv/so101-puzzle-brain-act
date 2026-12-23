"""Offline screen for clearance rewards. No dependency of the deployed policy."""

from pathlib import Path

import numpy as np

from pixel_layout import sample

OUT = Path("outputs/closed")
DATA = Path("data/float")


def export():
    import torch

    weights = torch.load(
        "checkpoints/closed/compare.pt",
        weights_only=True,
        map_location="cpu",
        mmap=True,
    )
    np.savez(
        OUT / "pre-site.npz",
        **{
            k.removeprefix("brain.site."): v.numpy()
            for k, v in weights.items()
            if k.startswith("brain.site.")
        },
    )


def placement_risk(dest):
    a = np.load(DATA / "chains.npy").reshape(-1, 14)
    b = np.vstack([np.load(DATA / f"shrink_{k}.npy") for k in ("old", "new")])
    c = np.load("data/closed/order.npy")
    y = np.r_[a[np.arange(len(a)), 10 + a[:, 3].astype(int)], b[:, -1], c[:, -1]]
    points = np.vstack([a[:, 1:3], b[:, 2:4], c[:, 3:5]])
    d = (points[None] - dest[:, None]) / [0.009, 0.022]
    kernel = np.exp(-0.5 * (d * d).sum(-1))
    return (kernel @ (1 - y) + 8 * (1 - y).mean()) / (kernel.sum(-1) + 8)


def fit(w):
    # Regression on categorical keys with targets averaged over sub-token poses
    # and gripper access directions. The visual key has an 8 mm receptive stride.
    dest = w["location.weight"].T
    keys = np.stack(np.meshgrid(np.arange(34), np.arange(34)), -1).reshape(
        -1, 2
    ) * 0.008 + [0.047, -0.133]
    rng = np.random.default_rng(907551)
    target = np.zeros((len(keys), len(dest)))
    for _ in range(32):
        p = keys + rng.uniform(-0.004, 0.004, keys.shape)
        d = abs(p[:, None] - dest).max(2)
        fingers = rng.uniform(0.077, 0.092, (len(keys), 1))
        target += (d < 0.070) + 0.38 * (d < fingers) + 0.045 * (d < 0.105)
    return {**w, "support.weight": (target / 32).astype("f")}


def score(w, indices):
    x = w["support.weight"][indices]
    q = (
        (x.transpose(0, 2, 1) @ w["score.weight"].T)
        + w["score.bias"]
        + w["prior"][None, :, None]
    )
    first = q.max(1).argmax(1)
    ids = np.arange(len(first))
    s = q[ids, :, first]
    logits = s + w["refine.weight"].T[s.argmax(1)]
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    return first, prob @ w["location.weight"].T


def metrics(w, p, first, where):
    obstacle = abs(p - where[:, None]).max(2)
    obstacle[np.arange(len(p)), first] = np.inf
    gap = obstacle.min(1)
    dest = w["location.weight"].T
    risk = placement_risk(dest)
    closest = ((dest - where[:, None]) ** 2).sum(2).argmin(1)
    hazard = risk[closest].mean()
    encroached = int((gap < 0.069).sum())
    close = int((gap < 0.080).sum())
    print(
        "n",
        len(gap),
        "clearance below 80/69 mm",
        close,
        encroached,
        "estimated release risk",
        round(hazard, 5),
        "different sites",
        len(np.unique(np.round(where * 1000), axis=0)),
        "first piece frequencies",
        np.bincount(first, minlength=4),
        flush=True,
    )
    return close, encroached, hazard


def check(old, new):
    ok = new[0] * 3 <= old[0] * 2 and new[1] <= old[1] and new[2] < old[2] + 0.01
    print("passes surrogate", bool(ok), flush=True)


def run():
    if not (OUT / "pre-site.npz").exists():
        export()
    pre = dict(np.load(OUT / "pre-site.npz"))
    seed = 550319
    p = np.stack([sample(seed, i)[0] for i in range(2048)])
    noise = np.random.default_rng(seed).normal(0, 0.002, p.shape)
    tokens = np.rint((p + noise - [0.047, -0.133]) / 0.008).astype(int).clip(0, 33)
    indices = tokens[:, :, 0] + 34 * tokens[:, :, 1]
    result = []
    for w in (pre, fit(pre)):
        first, where = score(w, indices)
        result.append(metrics(w, p, first, where))
    check(*result)


if __name__ == "__main__":
    run()
