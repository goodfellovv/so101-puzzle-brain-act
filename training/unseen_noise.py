"""Small-signal diagnostic of a learned response to noisy in-hand observations."""

from pathlib import Path

import numpy as np

DATA = Path("data/unseen")


def fit(train):
    # Instrument the response with measurement noise injected independently of the object.
    # Preserve the intercept so the change is distinct from a refit of the embedding bias.
    result = {}
    for code in np.unique(train[:, 1]):
        t = train[train[:, 1] == code]
        grasp, noise, dx, dy = t[:, 6:10].T
        u = grasp + noise
        y = np.stack([dx, dy], 1)
        w = np.minimum(1, 2.0 / np.maximum(np.linalg.norm(y, axis=1), 0.01))
        design = np.stack([grasp, noise, np.ones_like(u)], 1)
        model = np.linalg.solve(
            (design.T * w) @ design + np.diag([0.6, 1.2, 0.01]), (design.T * w) @ y
        )
        slope = model[1]
        z = u - np.mean(u)
        effect = z[:, None] * slope[None]
        change = -np.sum(w[:, None] * effect * y) / (
            np.sum(w[:, None] * effect**2) + 10
        )
        result[int(code)] = (slope, change, float(u.mean()))
    return result


def estimate(params, probe):
    old = probe[:, 8:10]
    prediction = old.copy()
    for code, (slope, d, avg) in params.items():
        subset = probe[:, 1] == code
        signal = probe[subset, 6:8].sum(-1)
        prediction[subset] += (signal - avg)[:, None] * slope[None] * d
    return np.linalg.norm(np.stack([old, prediction], 1), axis=2)


def main():
    est = fit(np.load(DATA / "scatter.npy"))
    print("gain by code", {c: float(np.round(1 + v[1], 3)) for c, v in est.items()})
    real = np.load(DATA / "depth-rgb.npy")[:, 0]
    passed = True
    for name, y in (
        ("dev", np.load(DATA / "scatter-dev.npy")),
        ("vision", np.delete(real, 6, axis=1)),
    ):
        assert set(y[:, 1]).issubset(est)
        delta = estimate(est, y)
        errors = (delta > 2).sum(0)
        high = np.quantile(delta, 0.95, axis=0)
        ok = high[1] <= 0.95 * high[0] and errors[1] <= errors[0] + 1
        print(
            name,
            len(y),
            "over2",
            errors.tolist(),
            "p95",
            high.round(3).tolist(),
            "passed",
            bool(ok),
        )
        passed &= bool(ok)
    print("passed", passed)


if __name__ == "__main__":
    main()
