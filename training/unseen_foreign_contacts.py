"""U330. Offline attribution of foreign-cube disturbances in partial sets."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate import checksum

SUITES = (16, 23, 46, 62, 82, 105, 141, 195, 224, 286)


def affected(cards):
    return [
        c for c in cards if not c["wanted"] and (c["shift_mm"] > 2 or c["lift_mm"] >= 5)
    ]


def event(row, card, xyz):
    k = card["body"]
    drift = np.linalg.norm(xyz[:, k] - xyz[0, k], axis=1)
    lift = xyz[:, k, 2] - xyz[0, k, 2]
    assert (
        abs(drift[-1] - card["shift_mm"]) < 1e-6
        and abs(max(lift) - card["lift_mm"]) < 1e-6
    )
    t = int(np.flatnonzero((drift > 2) | (lift >= 5))[0])
    requests = [(a, g[0]) for a, _, g in row["decisions"] if g is not None and a < t]
    if not requests:
        return "no_goal", t, None, False
    start, part = requests[-1]
    matches = [c["body"] for c in row["cards"] if c["wanted"] and c["part"] == part]
    if not matches:
        return "absent", t - start, None, False
    (j,) = matches
    d = float(np.linalg.norm(xyz[start, k, :2] - xyz[start, j, :2]))
    peak = xyz[start : t + 1, j, 2].max()
    label = (
        "before_lift" if peak <= 45 else "raised" if xyz[t, j, 2] > 45 else "after_lift"
    )
    return label, t - start, round(d, 2), bool(d <= 80 and t - start <= 160)


def run():
    totals = Counter()
    for suite in SUITES:
        (folder,) = Path(f"outputs/unseen/u{suite}").glob(
            "acceptance-unseen-partial-v1-*"
        )
        trials = json.loads((folder / "results.json").read_text())["trials"]
        assert len(trials) == 10
        for row in trials:
            trace = folder / f"{row['index']:02}.npz"
            assert checksum(trace) == row["trace_sha256"]
            totals["episodes"] += 1
            totals["failures"] += int(not row["success"])
            disturbed = affected(row["cards"])
            assert row["others_untouched"] == (not disturbed)
            if not disturbed:
                continue
            assert not row["success"]
            totals["episodes_with_contact"] += 1
            totals["otherwise_correct"] += int(
                row["available"] == row["placed"] == row["predicted"]
                and row["count"] == row["number"]
                and row["stopped"]
                and row["withdrawn"]
                and row["correct_queries"]
            )
            with np.load(trace) as z:
                xyz = z["qpos"][:, 6:].reshape(-1, 4, 7)[:, :, :3] * 1000
            for card in disturbed:
                what, t, d, near = event(row, card, xyz)
                totals[what] += 1
                totals["disturbed"] += 1
                totals["early_near"] += near
                print(
                    suite,
                    row["index"],
                    card["body"],
                    "cause window",
                    what,
                    t,
                    d,
                    near,
                    "shift",
                    round(card["shift_mm"], 2),
                    "lift",
                    round(card["lift_mm"], 2),
                    flush=True,
                )
    assert totals["episodes"] == 100
    print(
        dict(totals),
        "passed",
        2 * totals["early_near"] >= totals["disturbed"],
        flush=True,
    )


if __name__ == "__main__":
    run()
