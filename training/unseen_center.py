"""Fit ACT's latent projection to measured landing deviations, offline only."""

import numpy as np
import torch

from evaluate import checksum
from floating_scene import remove_tape
from reference_policy import load
from sim import CELL_CENTERS, Sim
from training.float_teacher import BOUNDS
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_more import CODES
from training.unseen_release_sweep import cases, metrics, test


def design(x):
    return np.column_stack(
        [np.ones(len(x)), (x[:, :2] - BOUNDS.mean(axis=0)) / np.ptp(BOUNDS, axis=0)]
    )


def residuals(data, code):
    y = data[data[:, 1] == code]
    assert len(y) == 48
    a = design(y[:, 4:6])
    errors = y[:, 8:10]
    # Downweight the influence of large uncontrolled slips.
    anchor = np.sign(CELL_CENTERS[code // 9]) * 0.26
    delta = anchor - errors
    weights = np.minimum(1, 1.35 / np.maximum(np.linalg.norm(delta, axis=1), 0.01))
    fit = np.linalg.solve(
        (a.T * weights) @ a + np.diag([0.6, 12, 12]), (a.T * weights) @ delta
    )
    return fit


@torch.no_grad()
def fit(act):
    rng = np.random.default_rng(76385229)
    y = np.load(DATA / "scatter.npy")
    factor = act.decoder.factor.weight
    # The final eight inputs encode return and rest. Preserve every other block.
    matrix = factor[:, -36 * 58 - 8 : -8].unflatten(1, (36, 58))
    for code in CODES:
        reg = residuals(y, code)
        pos = rng.uniform(*BOUNDS, size=(2048, 2))
        shift = torch.tensor(rng.normal(0, 1.8, (len(pos), 1)), dtype=torch.float32)
        desired = pos + 0.001 * (design(pos) @ reg)

        def encode(x, shift=shift):
            inp = torch.cat([torch.tensor(x, dtype=torch.float32), shift], 1)
            return torch.cat(
                [torch.ones_like(shift), shift, act.location(inp)], 1
            ).double()

        x, target = encode(pos), encode(desired)
        block = matrix[:, code]
        before = block.double()
        change = (target - x) @ before.T
        update = torch.linalg.solve(
            x.T @ x + 1.0e-5 * torch.eye(x.size(1), dtype=x.dtype), x.T @ change
        )
        block.copy_(before + update.T)
        err = ((x @ block.double().T - target @ before.T).norm() / change.norm()).item()
        print(
            "code",
            code,
            "training bias mm",
            reg[0].round(3),
            "relative error",
            round(err, 5),
        )
        assert err < 0.05


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u49.npy"
    path = MODELS / "u49.pt"
    if dest.exists():
        raise FileExistsError(dest)
    act = load(MODELS / "u14.pt").act
    if path.exists():
        act.decoder.factor.load_state_dict(torch.load(path, weights_only=True))
    else:
        fit(act)
        torch.save(act.decoder.factor.state_dict(), path)
    print("frozen", checksum(path), flush=True)
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    old = np.load(DATA / "u30.npy")[:, 0]
    records = []
    try:
        with np.load("data/D040.npz") as archive:
            for i, key, c, site, face, mask, true, err, y in cases(env, archive, act):
                np.testing.assert_array_equal(
                    [i, key, *site, mask, face, true, err, 0], old[i, :9]
                )
                for cmd in np.clip(y[:65], *env.model.actuator_ctrlrange.T):
                    env.step(cmd, render=False, telemetry=False)
                stats = test(env, y[65:118], site, c, face, mask)
                records.append([old[i], [*old[i, :8], 1, *stats]])
                if (i + 1) % 32 == 0:
                    print("pairs", i + 1, flush=True)
                    np.save(dest.with_suffix(".tmp.npy"), records)
    finally:
        env.close()
    assert len(records) == 192
    dest.with_suffix(".tmp.npy").rename(dest)
    values = np.asarray(records)
    metrics(values)
    miss = (1 - values[..., -4]).sum(0)
    damage = (1 - values[..., -5]).sum(0)
    p95 = np.quantile(np.linalg.norm(values[..., -8:-6], axis=-1), 0.95, axis=0)
    print(
        "U49 passed",
        miss[0] > 0
        and miss[1] <= 0.8 * miss[0]
        and damage[1] <= damage[0]
        and p95[1] < p95[0],
        flush=True,
    )


if __name__ == "__main__":
    run()
