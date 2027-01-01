"""Measure synchronization of unladen arm movement in the training data alone."""

import numpy as np


def unladen():
    x = np.load("data/closed/attention.npy")
    split = np.where((x[:-1, 13:] != x[1:, 7:13]).any(1))[0] + 1
    clips = np.split(x, split)[10:18]
    opened = []
    for c in clips:
        key = c[:, 0].astype(int)
        first = np.r_[0, np.where(np.diff(key))[0] + 1]
        assert len(np.unique(key)) == len(first) == 240
        if not opened:
            order = key[first]
        np.testing.assert_array_equal(order, key[first])
        moving = np.diff(np.r_[first, len(c)]) == 1
        # Both requested and measured. Less than a degree away from open.
        open_hand = c[first][:, [6, 12, 18]].min(1) > 1.73
        opened.append(moving & open_hand)
    return order, np.array(opened)


if __name__ == "__main__":
    tokens, available = unladen()
    ids = np.where(available.all(0))[0]
    common = np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
    print("open, one use", available.sum(1))
    print(
        "common",
        len(ids),
        "segments",
        [len(t) for t in common],
        "passed",
        len(ids) >= 40,
    )
