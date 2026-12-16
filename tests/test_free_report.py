"""Offline-only checks for the coverage and failure report."""

import numpy as np

from report_free import repeated_tail


def test_short_and_nonrepeating():
    assert repeated_tail(np.empty((0, 6))) is None
    assert repeated_tail(np.arange(300).reshape(-1, 6)) is None
    assert repeated_tail(np.zeros((3, 6))) == {
        "start": 0,
        "period": 1,
        "complete_blocks": 3,
    }


def test_periodic_tail_after_progress():
    unique = np.arange(600).reshape(-1, 6)
    repeated = np.tile(unique[:39], (5, 1))[: 4 * 39 + 6]
    assert repeated_tail(np.vstack((unique, repeated))) == {
        "start": 100,
        "period": 39,
        "complete_blocks": 4,
    }
