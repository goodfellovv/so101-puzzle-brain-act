"""Generate translated demonstration labels offline; fit the single ACT output projection."""

import math

import numpy as np
import torch

from brain_act.adapted import load
from brain_act.floating import FreeDecoder
from training.float_data import BASE, OUT
from training.float_data import BOUNDS as FULL
from training.float_teacher import BOUNDS, Demonstrations, demos


def basis(m):
    # Regression on the temporal representations of the already-trained Transformer.
    lengths = [80] + [145] * 3 + [288] * 18 + [156] * 36 + [52, 16] + [156] * 4
    keys = [(i, j) for i, n in enumerate(lengths) for j in range(math.ceil(n / 16))]
    eye, blocks = torch.eye(64), torch.eye(18)
    h = torch.cat(
        [m.expand(m.decode(eye[i : i + 1], blocks[j : j + 1])) for i, j in keys]
    )
    return keys, h.double().numpy()


@torch.no_grad()
def train(
    full=False, calibrate=False, neighbors=False, edges=False, shrink=False, gap=False
):
    if gap:
        shrink = True
    if shrink:
        edges = True
    if edges:
        neighbors = True
    bounds = FULL if full else BOUNDS
    torch.set_num_threads(1)
    torch.manual_seed(47816)
    torch.backends.nnpack.set_flags(False)
    m = FreeDecoder().eval()
    baseline = load(BASE).act.decoder
    m.load_state_dict(
        {
            k: v
            for k, v in baseline.state_dict().items()
            if not k.startswith("commands.")
        },
        strict=False,
    )
    layer = m.location[0]
    layer.weight.mul_(1.5 if full else 0.67)
    layer.weight[:, 2].mul_(0.09)
    center = bounds.mean(0)
    layer.weight[:, :2].div_(torch.tensor(np.ptp(bounds, axis=0) * 0.7))
    layer.bias.sub_(layer.weight[:, :2] @ torch.tensor(center).float())
    keys, h = basis(m)
    rng = np.random.default_rng(126812 if full else 370288)
    n = 680
    site = rng.uniform(*bounds, (n + 96, 2))
    shift = rng.uniform(-3.85, 3.85, len(site))
    location = m.location(torch.tensor(np.c_[site, shift]).float()).double().numpy()
    X = np.c_[np.ones(len(site)), shift, location]
    inv = np.linalg.pinv(X[:n], rcond=2e-6)
    solver = Demonstrations()
    fit = np.empty((len(keys), 96, 58))
    ids = [0, 1, *range(90, 146)]
    fit[:] = 0
    original = (
        baseline.commands.weight.detach().numpy().transpose(1, 0, 2).reshape(896, -1)
    )
    print("queries", len(keys), "demonstrations", n, flush=True)
    fit[:, :, :2] = (
        h @ original.reshape(896, 96, 90)[:, :, :2].reshape(896, -1)
    ).reshape(-1, 96, 2)
    val = []
    invalid = []
    for i, version in enumerate(demos()):
        if version[0, 90, 3] < 1:
            continue
        y = version[0] + shift[:, None, None] * version[1]
        destination = site
        if calibrate or neighbors:
            from training.float_calibration import features
            from training.float_data import DATA

            target_shift = (
                features(site, shift)
                @ np.load(DATA / ("revised.npy" if neighbors else "calibration.npy"))[i]
            )
            if edges:
                from training.float_workspace import edge_basis

                delta = edge_basis(site) @ np.load(DATA / "edge_labels.npy")[i]
                if shrink:
                    # Trust measured boundary effects at the boundary. The original
                    # demonstrations remain strong near the horizontal centerline.
                    factor = (site[:, 1:2] / BOUNDS[1, 1]) ** 2
                    delta = delta * (0.08 + 0.92 * factor)
                target_shift += delta
            if gap:
                target_shift += np.load(DATA / "gap.npy")[i]
            destination = site + target_shift / 1000
        target = solver.targets(y, destination)
        if i == 0:
            check = solver.targets(y[:2], np.array([[0.24, 0], [0.24, 0]]))
            print("identity", np.abs(check[:, :, :5] - y[:2, :, :5]).max(), flush=True)
        target = np.pad(target, ((0, 0), (0, 4), (0, 0)), mode="edge")
        beta = inv @ target[:n].reshape(n, -1)
        prediction = (X[n:] @ beta).reshape(-1, 160, 6)
        test = target[n:]
        err = np.abs(prediction - test)
        val.extend(err[:, 90, :5].max(1))
        bad = (
            (test[:, :, :5] < solver.lo[:5] - 0.0001)
            | (test[:, :, :5] > solver.hi[:5] + 0.0001)
        ).any((1, 2))
        invalid.extend(bad)
        if bad.any():
            print(
                "limits",
                i,
                int(bad.sum()),
                np.round(site[n:][bad].mean(0), 3),
                flush=True,
            )
        start = keys.index((22 + i, 0))
        fit[start : start + 10] = beta.T.reshape(10, 96, 58)
    print(
        "validation n",
        len(val),
        "p50,95,max",
        np.percentile(val, [50, 95, 100]),
        "limit rate",
        np.mean(invalid),
        flush=True,
    )
    w = np.linalg.pinv(h, rcond=1e-10) @ fit.reshape(len(keys), -1)
    print(
        "projection residual",
        np.max(np.abs(h @ w - fit.reshape(len(keys), -1))),
        flush=True,
    )
    base = m.commands.weight.view(96, 146, 896)
    base[:, :90] = baseline.commands.weight.permute(0, 2, 1)
    base[:, ids, :] = torch.from_numpy(w.reshape(896, 96, 58).transpose(1, 2, 0))
    name = (
        "gap.pt"
        if gap
        else "shrink.pt"
        if shrink
        else "edges.pt"
        if edges
        else "f02.pt"
        if full
        else "decoder.pt"
    )
    torch.save(m.state_dict(), OUT / name)


if __name__ == "__main__":
    import sys

    train(
        "--full" in sys.argv,
        "--calibrate" in sys.argv,
        "--neighbors" in sys.argv,
        "--edges" in sys.argv,
        "--shrink" in sys.argv,
        "--gap" in sys.argv,
    )
