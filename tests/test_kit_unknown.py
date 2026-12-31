"""Foreign texture generation and result accounting stay outside the controller."""

import numpy as np
import torch

from training.kit_reject import quality
from training.kit_unseen import patterns, spots, summarize


def test_new_materials_are_reproducible_and_change_all_faces():
    for factory in (patterns, spots):
        for face in range(6):
            a = factory(405, face, 64)
            assert a.shape == (4, 64, 64, 3) and a.dtype == np.uint8
            np.testing.assert_array_equal(a, factory(405, face, 64))
            for b in (factory(406, face, 64), factory(405, (face + 1) % 6, 64)):
                assert (a != b).any((1, 2, 3)).all()


def test_success_does_not_ignore_extra_parts():
    good = {
        "success": True,
        "choice": True,
        "extra": False,
        "missing": False,
        "false_full": False,
    }
    rows = [{"truth": [0, 1], "novel": good.copy()} for _ in range(160)]
    assert summarize(rows, "novel")["gate"]
    for row in rows[:9]:
        row["novel"].update(success=False, extra=True)
    stats = summarize(rows, "novel")
    assert stats["success"] == 151 and stats["extra"] == 9 and not stats["gate"]


def test_rejection_compares_requested_kit_even_when_empty():
    class Perfect:
        def decode(self, x):
            return x * 2 - 1, torch.eye(5)[x.sum(-1).long()]

    k = torch.zeros(256, 2, 4)
    k[:102, 0] = 1
    n = torch.zeros(128, 2, 4)
    assert quality(Perfect(), (k, k), (n, n))[1]
    wrong = n.clone()
    wrong[1:12:2, 1, 1] = 1
    wrong[2:12:2, 0, 1] = 1
    assert not quality(Perfect(), (k, k), (wrong, n))[1]
