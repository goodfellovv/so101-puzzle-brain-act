"""Offline tail-risk study. A successful candidate is distilled to ordinary ACT MLPs."""

from itertools import product

import numpy as np
import torch

from evaluate import checksum
from reference_policy import load
from training.closed_risk import distill, solve, validation
from training.kit_data import prepare
from training.unseen_allrisk import risk
from training.unseen_grip_data import DATA, MODELS
from training.unseen_risk import read


def summarize(choice, p):
    dist = np.ones(1)
    for row in choice[3]:
        dist = np.convolve(dist, np.bincount(row.ravel(), minlength=5) / row.size)
    return (
        dist[11:].sum().item(),
        dist[14:].sum().item(),
        p[choice[2]].mean().item(),
        choice[3].mean().item(),
    )


def collect(p, original):
    pool = [{} for _ in range(4)]
    proposals = [original]
    for cost in np.geomspace(0.005, 0.6, 39):
        for margin in (0, 0.012, -0.003):
            proposals.append(solve(p, cost, margin))
    for candidate in proposals:
        for i, piece in enumerate(zip(*candidate, strict=True)):
            _, _, codes, t = piece
            if t.max() > 4 or p[codes].max() >= 1:
                continue
            key = tuple(np.bincount(t.ravel(), minlength=5))
            if key not in pool[i] or p[codes].mean() < p[pool[i][key][2]].mean():
                pool[i][key] = piece
    return pool


def run():
    prepare()
    torch.manual_seed(17314849)
    dest = MODELS / "u48.pt"
    if dest.exists():
        raise FileExistsError(dest)
    act = load(MODELS / "u22.pt").act
    original = read(act)
    p = risk(np.load(DATA / "scatter.npy"), prior=True)
    reference = summarize(original, p)
    print("base P11, P14, risk, mean turns", reference, flush=True)
    pool = collect(p, original)
    print("distinct histograms", [len(d) for d in pool], flush=True)
    options = []
    for assignment in product(*(cell.values() for cell in pool)):
        candidate = tuple(np.stack(t) for t in zip(*assignment, strict=True))
        quality = summarize(candidate, p)
        if (
            quality[2] <= reference[2] + 0.006
            and quality[1] <= reference[1]
            and quality[3] <= reference[3]
        ):
            options.append((quality, candidate))
    if not options:
        print("passed False, no feasible option")
        return
    best, choice = min(options, key=lambda x: x[0])
    print("candidate", best, "options", len(options), flush=True)
    if best[0] > 0.85 * reference[0]:
        print("passed False, insufficient time reserve")
        return
    action, alt, codes, _ = choice
    validation(action, alt, codes)
    distill(act, action, alt)
    for v, w in zip(read(act), choice, strict=True):
        np.testing.assert_array_equal(v, w)
    heldout = np.load(DATA / "scatter-dev.npy")
    fail, damage = risk(heldout), risk(heldout, -2)
    a, b = [fail[x].mean() for x in (original[2], codes)]
    x, y = [damage[z].mean() for z in (original[2], codes)]
    print("D048 miss", a, b, "damage", x, y, flush=True)
    weights = {
        k: v
        for k, v in act.state_dict().items()
        if k.startswith(("policy.", "strategy.effort."))
    }
    torch.save(weights, dest)
    print("candidate", checksum(dest), "passed", b <= a + 0.004 and y <= x, flush=True)


if __name__ == "__main__":
    run()
