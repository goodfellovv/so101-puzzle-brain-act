"""Explore reliability of equivalent wrist grasp choices offline on training labels."""

import numpy as np
import torch

from brain_act.floating import load
from training.float_data import DATA, OUT
from training.train_brain import ALL, TRANSFORMS, Z, token


def incidence():
    moves = np.array([[token(t @ r) for t in TRANSFORMS] for r in ALL])
    variants = np.array([[token(r @ x) for x in ALL] for r in (Z.T, Z)])
    valid = [token(np.linalg.matrix_power(Z, -h)) for h in range(-1, 2)]
    return moves, variants, valid


def modes(net):
    c, k, h = torch.cartesian_prod(torch.arange(4), torch.arange(24), torch.arange(4)).T
    return (
        net.contact.motor(
            torch.cat([torch.eye(4)[c], torch.eye(24)[k], torch.eye(4)[h]], 1)
        )
        .argmax(-1)
        .numpy()
        .reshape(4, 24, 4)
    )


def rates():
    a = np.load(DATA / "chains.npy").reshape(-1, 14)
    b = np.vstack([np.load(DATA / f"shrink_{group}.npy") for group in ("old", "new")])
    risk = np.ones(36)
    for i in np.unique(b[:, 0]).astype(int):
        x = a[a[:, 4] == i]
        y = b[b[:, 0] == i]
        # Smooth with independent placement estimates and a weak prior.
        risk[i] = (1 + len(x) - x[:, 10 + i // 9].sum() + len(y) - y[:, -1].sum()) / (
            20 + len(x) + len(y)
        )
    return risk


def evaluate(labels, risk):
    moves, variants, valid = incidence()
    n = np.zeros((4, 24), int)
    end = np.zeros_like(n)
    for c, k in np.ndindex(4, 24):
        state = k
        prev = 3
        for j in range(7):
            cmd = labels[c, state, prev]
            if cmd >= 3:
                assert valid[cmd - 3] == state and prev < 3
                n[c, k] = j
                end[c, k] = c * 9 + prev * 3 + cmd - 3
                break
            state = moves[state, cmd]
            prev = cmd
        else:
            raise ValueError("Cycle")
    alt = n[:, variants]
    shorter = alt < n[:, None, :]
    equal = alt == n[:, None, :]
    safer = risk[end[:, variants]] + 0.015 < risk[end[:, None, :]]
    prefer = shorter | (equal & safer)
    return n, end, shorter, prefer


def report(labels, risk, prefer):
    n, end, _shorter, _safer = evaluate(labels, risk)
    _, variants, _ = incidence()
    actual = np.where(prefer, end[:, variants], end[:, None, :])
    total = np.where(prefer, n[:, variants], n[:, None, :])
    print(
        "commands",
        np.round(total.mean(), 4),
        "risk",
        np.round(risk[actual].mean(), 5),
        "by cell",
        risk[actual].mean((1, 2)).round(4),
        "counts",
        np.bincount(actual.flatten(), minlength=36),
        flush=True,
    )
    return total, risk[actual]


def improve(labels, risk, step=1.0):
    moves, _, valid = incidence()
    target = labels.copy()
    for c in range(4):
        cost = np.full((24, 4, 6), 100.0)
        # Only terminals for which the pre-trained policy actually learned to release.
        for h, state in enumerate(valid):
            for p in range(3):
                if labels[c, state, p] == 3 + h:
                    cost[state, p, h + 3] = risk[c * 9 + p * 3 + h]
        for _ in range(8):
            cost[:, :, :3] = step + cost.min(-1)[moves, np.arange(3)][:, None, :]
        original = labels[c]
        original_cost = np.take_along_axis(cost, original[:, :, None], axis=-1)[:, :, 0]
        target[c] = np.where(
            original_cost <= cost.min(-1) + 0.012, original, cost.argmin(-1)
        )
    return target


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    net = load(OUT / "f26.pt").act
    labels = modes(net)
    risk = rates()
    print("estimated error by query", risk.round(3), flush=True)
    n, _end, shorter, prefer = evaluate(labels, risk)
    t, r = report(labels, risk, shorter)
    report(labels, risk, prefer)
    revised = improve(labels, risk)
    print("differences", np.sum(labels != revised), flush=True)
    n2, _end2, _shorter2, prefer2 = evaluate(revised, risk)
    t2, r2 = report(revised, risk, prefer2)
    print(
        "increased",
        np.sum(t2 > t),
        "alternative only increase",
        np.sum(n2 > n),
        "reduction",
        1 - r2.mean() / r.mean(),
        flush=True,
    )


if __name__ == "__main__":
    run()
