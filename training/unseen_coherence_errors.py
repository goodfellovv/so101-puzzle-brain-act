"""Which part of local wrist refinement fails on commonly coloured prints?"""

import numpy as np


def main():
    with np.load("data/unseen/u80.npz") as data:
        raw, shift, yaw = data["scores"].transpose(2, 0, 1)
        free = data["labels"][..., 5] == 0
    edge = (np.arange(len(free)) % 8 >= 4)[:, None] & (np.arange(4) == 3)
    usable = free & (shift <= 10)
    miss = ((shift >= 3) | (yaw >= 10)) & usable
    fractions = []
    for group in (usable, usable & ~edge, usable & edge):
        errors = miss & group
        rate = errors.sum() / group.sum()
        fractions.append(rate)
        print(
            "usable",
            group.sum(),
            "minor",
            errors.sum(),
            "rate",
            round(float(rate), 5),
            "shift",
            (errors & (shift >= 3)).sum(),
            "yaw",
            (errors & (yaw >= 10)).sum(),
            "p95 before mm, after mm, yaw deg",
            [float(np.quantile(x[group], 0.95)) for x in (raw, shift, yaw)],
        )
    print(
        "actionable",
        (miss & (yaw >= 10)).sum() >= 0.6 * miss.sum()
        or fractions[2] >= 2 * fractions[1],
    )


if __name__ == "__main__":
    main()
