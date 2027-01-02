"""Public schedule tests. Neither simulator nor weights are required."""

import json
from pathlib import Path

import pytest

from evaluate import evaluate
from library_series import (
    BOXES,
    PRINTS,
    REFERENCE,
    STICKERS,
    UNSEEN,
    VARIETY,
    cases,
    kit_at,
    variety_files,
)
from training.unseen_variety import DEV, schedule


def test_recorded_single_box_still_uses_original_inputs():
    actual = ["data/unseen/kitchen.zip", "experiments/unseen/cards/kitchen.json"]
    for dist in UNSEEN:
        p = {"kit": actual, "distribution": dist}
        assert kit_at(p, None) == tuple(map(Path, actual))
    stamped = [*actual, "experiments/unseen/u334/layout.json"]
    assert kit_at({"kit": stamped, "distribution": STICKERS}, 7) == tuple(
        map(Path, stamped)
    )
    assert cases(DEV, STICKERS) == cases(DEV, VARIETY) == cases(DEV, UNSEEN[0])


def test_public_schedule_uses_all_archives_and_maps():
    p = schedule(DEV)
    contents = [kit_at(p, i) for i in range(10)]
    assert len(BOXES) == len(set(BOXES)) == 10
    assert {k[0].stem for k in contents} == set(BOXES)
    assert sorted(str(f) for group in contents for f in group) == sorted(p["kit"])
    assert [str(f) for f in variety_files(DEV)] == p["kit"]
    assert {pair[0] for pair in p["cases"]} == set(range(12, 18))
    for k in contents:
        assert k[0].stem == k[1].stem
        assert len(json.loads(k[1].read_text())) == 6
        if k[0].stem in PRINTS:
            assert (
                k[2].relative_to("experiments/unseen").as_posix() == PRINTS[k[0].stem]
            )
        else:
            assert len(k) == 2


def test_swapped_inputs_fail():
    p = schedule(DEV)
    for i in range(len(p["kit"])):
        for j in range(i):
            changed = p["kit"].copy()
            changed[i], changed[j] = changed[j], changed[i]
            with pytest.raises(ValueError):
                kit_at({**p, "kit": changed}, 1)
    with pytest.raises(ValueError):
        kit_at({**p, "cases": [[12, 3], *p["cases"][1:]]}, 0)
    for bad in [None, -1, 10, True]:
        with pytest.raises(ValueError):
            kit_at(p, bad)


def test_no_manual_box_at_evaluation(tmp_path):
    p = tmp_path / "unused.pt"
    p.touch()
    with pytest.raises(ValueError, match="manual artwork"):
        evaluate(REFERENCE, p, out=tmp_path, distribution=VARIETY, kit=[p, p])
    with pytest.raises(ValueError, match="sticker-map"):
        evaluate(REFERENCE, p, out=tmp_path, distribution=VARIETY, sticker_map=p)
    assert list(tmp_path.iterdir()) == [p]
