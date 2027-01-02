"""Scene identity and registered identity are independent in a multi-kit model."""

import json
from pathlib import Path

import numpy as np
import pytest

from library_scene import COMMANDS
from library_trial import KitTask
from reference_protocol import bind_catalogue, catalogue_index
from reference_scene import commands, sources
from reference_setup import names
from training.unseen_widen import ENLARGED, read


def test_catalogue_keeps_physical_ids_and_scores_registered_index():
    other = tuple(f"Собери товар {i}." for i in range(6))
    new = tuple(f"Собери дом {i}." for i in range(6))
    state = {"sources": [1, 2], "names": names(COMMANDS + other + new)}
    ids = np.array([3, 5, 8, 9])
    task = KitTask(13, ids.copy())
    meta = bind_catalogue(task, state, 2, COMMANDS + new)
    assert meta == {"catalogue_index": 3, "catalogue_size": 4}
    assert task.kit == 2 and task.face == 1
    np.testing.assert_array_equal(task.ids, ids)
    assert task.collection_matches(np.eye(4)[3])
    assert not task.collection_matches(np.eye(4)[2])
    fruit = KitTask(0, ids)
    bind_catalogue(fruit, state, 2, COMMANDS + new)
    assert fruit.collection_matches(np.eye(4)[0])
    assert not fruit.collection_matches(np.zeros(4))
    with pytest.raises(ValueError, match="different"):
        catalogue_index(state, 3, COMMANDS + new)
    with pytest.raises(ValueError, match="Command memory"):
        catalogue_index(state, 1, COMMANDS + new)
    with pytest.raises(ValueError, match="different"):
        catalogue_index(dict(state, sources=[2, 2]), 2, COMMANDS + new)
    single = {"sources": 2, "names": names(COMMANDS + new)}
    assert bind_catalogue(task, single, 2, COMMANDS + new) == {}
    assert task.collection_matches(np.eye(3)[2])


@pytest.mark.parametrize(("key", "slot"), [("toys", 4), ("music", 5), ("ocean", 6)])
def test_registered_cards_preserve_names(key, slot):
    kit = (Path(f"data/unseen/{key}.zip"), Path(f"experiments/unseen/cards/{key}.json"))
    if not ENLARGED.is_file() or not kit[0].is_file():
        pytest.skip("install U298 and the public illustration sheets")
    state = read(ENLARGED)
    text = commands(*kit)
    assert len(json.loads(kit[1].read_text())) == 6
    assert catalogue_index(state, sources(*kit), text) == slot
