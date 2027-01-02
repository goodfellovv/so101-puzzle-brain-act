"""Install a third visual collection on identical MuJoCo dynamics, outside inference."""

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluate import checksum
from floating_scene import remove_tape
from library_scene import COMMANDS, ROOT
from pixel_render import PixelSim
from reference_setup import card, names
from sim import CUBES, SCENE_PATH
from trio_scene import TrioSim


def commands(archive, manifest, sticker_map=None):
    _, requested = card(archive, json.loads(manifest.read_text()))
    all_requests = COMMANDS + requested
    names(all_requests)
    return all_requests


def sources(archive, manifest, sticker_map=None):
    return {"archive": checksum(archive), "card": checksum(manifest)}


def layout_of(sticker_map):
    if sticker_map is None:
        return None
    from sticker_registration import validate

    layout = json.loads(sticker_map.read_text())
    validate(layout)
    return layout


def stage(directory, archive, manifest, *, public=False, stickers=None):
    base = SCENE_PATH.parent if public else ROOT / "sim"
    textures = sorted((base / "textures").glob("*.png"))
    if len(textures) != (24 if public else 48):
        raise ValueError("Prepare fruit and stories using python -m library_scene")
    commands(archive, manifest)
    labels = [r[0] for r in json.loads(manifest.read_text())]
    paths = [(f"{label}{part}.jpg", 0) for part in range(1, 5) for label in labels]
    if stickers is not None:
        paths = [(f"{labels[p]}{q + 1}.jpg", k) for row in stickers for p, q, k in row]
    out = directory / "textures"
    out.mkdir()
    (directory / "assets").symlink_to((base / "assets").resolve())
    for item in textures:
        (out / item.name).symlink_to(item.resolve())
    xml = ET.parse(base / "scene.xml")
    assets = xml.find("asset")
    if public:
        # Keep the second bank of foreign textures outside the registered
        # vocabulary. A public evaluation needs no private illustration archive.
        from training.trio_sources import art

        deck = [art(972860521, f, 128) for f in range(6)]
        for i in range(24):
            name = f"story_{i}"
            Image.fromarray(deck[i % 6][i // 6, ::-1]).save(out / (name + ".png"))
            ET.SubElement(
                assets,
                "texture",
                name=name,
                type="2d",
                file=name + ".png",
                vflip="true",
            )
            ET.SubElement(
                assets, "material", name=name, texture=name, specular="0", shininess="0"
            )
    with ZipFile(archive) as data:
        for i, (key, turn) in enumerate(paths):
            name = f"custom_{i}"
            with Image.open(io.BytesIO(data.read(key))) as source:
                image = source.convert("RGB")
                if turn:
                    image = image.rotate(turn * 90)
                # Bound simulator texture memory for large scans. Registration
                # always reads the supplied JPEGs at their original resolution.
                if image.width > 640:
                    image = image.resize((640, 640))
                image.save(out / (name + ".png"))
            ET.SubElement(
                assets,
                "texture",
                name=name,
                type="2d",
                file=name + ".png",
                vflip="true",
            )
            ET.SubElement(
                assets, "material", name=name, texture=name, specular="0", shininess="0"
            )
    xml.write(directory / "scene.xml", encoding="utf-8")
    return directory / "scene.xml"


class ReferenceSim(TrioSim):
    def __init__(self, archive, manifest, sticker_map=None, *, public=False):
        self.stickers = layout_of(sticker_map)
        with TemporaryDirectory(prefix="so101-card-") as directory:
            scene = stage(
                Path(directory),
                archive,
                manifest,
                public=public,
                stickers=self.stickers,
            )
            PixelSim.__init__(self, path=scene)
        remove_tape(self)
        self.plates = np.array(
            [
                [self.model.geom(f"{cube}_face_{face}").id for face in range(6)]
                for cube in CUBES
            ]
        )
        self.artwork = np.vstack(
            [
                self.model.geom_matid[self.plates],
                *[
                    np.array(
                        [self.model.material(f"{kit}_{i}").id for i in range(24)]
                    ).reshape(4, 6)
                    for kit in ("story", "custom")
                ],
            ]
        )
