"""Contract tests for the generic registration scene and the new illustrations."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from evaluate import checksum
from library_scene import COMMANDS, ROOT
from reference_benchmark import FROZEN, VEGETABLES
from reference_scene import commands, stage
from reference_setup import BASES
from training.vegetables import MANIFEST, pack


def test_print_tiling(tmp_path):
    archive = tmp_path / "vegetables.zip"
    pack(archive)
    assert checksum(archive) == VEGETABLES
    labels = commands(archive, MANIFEST)
    assert labels[:12] == COMMANDS
    assert labels[12:] == tuple(row[1] for row in json.loads(MANIFEST.read_text()))
    with Image.open(MANIFEST.with_suffix(".png")) as img, ZipFile(archive) as z:
        # Reconstruct the atlas by number and compare to the original up to JPEG noise.
        atlas = np.zeros_like(np.asarray(img))
        for i, (name, _) in enumerate(json.loads(MANIFEST.read_text())):
            for j in range(4):
                x = (2 * (i % 3) + j % 2) * 256
                y = (2 * (i // 3) + j // 2) * 256
                with z.open(f"{name}{j + 1}.jpg") as f, Image.open(f) as tile:
                    atlas[y : y + 256, x : x + 256] = np.asarray(tile)
        assert np.mean(np.abs(atlas.astype(float) - np.array(img))) < 3


def test_isolated_scene(tmp_path):
    if not (ROOT / "sim/scene.xml").is_file():
        pytest.skip("prepare two source kits")
    archive = tmp_path / "tiles.zip"
    pack(archive)
    scene = stage(tmp_path, archive, MANIFEST)
    tree = ET.parse(scene)
    names = [m.get("name") for m in tree.findall("asset/material")]
    assert names[-24:] == [f"custom_{i}" for i in range(24)]
    assert len(list((tmp_path / "textures").glob("*.png"))) == 72
    with ZipFile(archive) as z:
        for i, (name, _) in enumerate(json.loads(MANIFEST.read_text())):
            for j in range(4):
                file = tmp_path / "textures" / f"custom_{6 * j + i}.png"
                with (
                    Image.open(file) as png,
                    z.open(f"{name}{j + 1}.jpg") as f,
                    Image.open(f) as src,
                ):
                    np.testing.assert_array_equal(np.array(src), np.array(png))


def test_preregistered_learned_modules():
    keys = json.loads(FROZEN.read_text())
    assert tuple(keys) == BASES
    log = Path("experiments/library/results/k56-build.log").read_text()
    assert all(f"'{k}': '{v}'" in log for k, v in keys.items())
    assert not any(f"k{n}" in keys for n in range(35, 44))
