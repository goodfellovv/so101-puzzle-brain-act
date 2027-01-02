"""U333. All axis-aligned views of re-labelled cubes, using the physical XML axes."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sticker_registration import standard, views


def bases():
    def parse(face):
        elem = ET.parse(Path("scene/scene.xml")).find(
            f".//geom[@name='cube_0_face_{face}']"
        )
        x, y = np.fromstring(elem.get("xyaxes"), sep=" ", dtype=int).reshape(2, 3)
        return np.stack((x, y, np.cross(x, y)), axis=1)

    return np.stack([parse(k) for k in range(6)])


def shuffled(rng):
    parts = np.stack([rng.permutation(4) for _ in range(6)])
    return [
        [[int(j), int(parts[j, i]), int(rng.integers(4))] for j in rng.permutation(6)]
        for i in range(4)
    ]


def test_standard():
    mapping = views(standard())
    assert (mapping[..., 1] == 0).all()
    assert (mapping[..., 0] == np.arange(24).reshape(4, 6)).all()


def test_poses():
    rng = np.random.default_rng(4133968)
    base = bases()
    # Independent enumeration of all outward normals and all ways to rotate
    # a print in its plate, using XML axes rather than the enrollment tables.
    right, up = base[:, :, 0], base[:, :, 1]
    normal = base[:, :, 2]
    possible = np.stack([right, up, -right, -up], axis=1)
    orientations = np.stack(
        [
            np.stack([r, np.cross(n, r), n])
            for n, axes in zip(normal, possible, strict=True)
            for r in axes
        ]
    )
    count = 0
    for _ in range(64):
        blocks = shuffled(rng)
        mapping = views(blocks)
        for block in blocks:
            physical = np.stack([possible[j, k] for j, (_, _, k) in enumerate(block)])
            ids = np.array([p + 6 * q for p, q, _ in block])
            for i, (wanted, quad, _) in enumerate(block):
                address = mapping[wanted, quad]
                assert tuple(address[wanted]) == (wanted + 6 * quad, 0)
                reorder = np.array(
                    [np.flatnonzero(address[:, 0] == v).item() for v in ids]
                )
                directions = possible[reorder, address[reorder, 1]]
                # Match the requested print frame, then look at every sticker
                # from 24 world orientations of the actual block.
                current = np.stack(
                    [physical[i], np.cross(normal[i], physical[i]), normal[i]], axis=1
                )
                virtual = orientations @ current @ base[wanted].T
                np.testing.assert_array_equal(
                    virtual @ directions.T, orientations @ physical.T
                )
                np.testing.assert_array_equal(
                    virtual @ normal[reorder].T, orientations @ normal.T
                )
                count += len(orientations)
    assert count == 64 * 4 * 6 * 24
    print("independent orientations", count, "stickers", count * 6)


@pytest.mark.parametrize(
    "bad",
    ([0, 0, 1.0], [0, False, 0], [6, 0, 0], [0, 0, -1], [0, 1, 0], [1, 0, 0], None),
)
def test_invalid(bad):
    layout = standard()
    layout[0][0] = bad
    with pytest.raises(ValueError):
        views(layout)
