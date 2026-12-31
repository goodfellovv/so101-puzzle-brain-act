"""Private training artwork and randomized simulator layouts. Never imported by policies."""

import io
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from floating_scene import remove_tape
from pixel_render import PixelSim
from sim import CUBES, SCENE_PATH

ROOT = Path("data/library")
NAMES = (
    ("клубника", "вишня", "банан", "яблоко", "груша", "виноград"),
    ("ряба", "мишка", "колобок", "петух", "лягушка", "репа"),
)
REQUESTS = (
    "клубнику",
    "вишню",
    "банан",
    "яблоко",
    "грушу",
    "виноград",
    "Рябу",
    "мишку",
    "колобка",
    "петуха",
    "лягушку",
    "репу",
)
COMMANDS = tuple(f"Собери {s}." for s in REQUESTS)


def tales():
    with ZipFile(ROOT / "tales.zip") as z:
        expected = [f"{s}{n}.jpg" for n in range(1, 5) for s in NAMES[1]]
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError("Expected the 24 numbered illustrations in tales.zip")
        for key in expected:
            if z.getinfo(key).file_size > 8_000_000:
                raise ValueError(key)
            with Image.open(io.BytesIO(z.read(key))) as source:
                if source.height != source.width or not 64 <= source.width <= 2048:
                    raise ValueError(key)
                yield source.convert("RGB")


def scene():
    # Keep compiler paths relative to an isolated local scene. Use only a fixed
    # manifest from the input archive. Never extract paths supplied by the ZIP.
    out = ROOT / "sim"
    (out / "textures").mkdir(exist_ok=True, parents=True)
    links = {"assets": SCENE_PATH.parent / "assets"}
    for i, image in enumerate(tales()):
        image.save(out / "textures" / f"story_{i}.png")
        key = f"cube_{i // 6}_face_{i % 6}.png"
        links["textures/" + key] = SCENE_PATH.parent / "textures" / key
    for name, target in links.items():
        path = out / name
        if not path.exists():
            path.symlink_to(target.resolve())
    xml = ET.parse(SCENE_PATH)
    materials = xml.find("asset")
    for i in range(24):
        name = f"story_{i}"
        ET.SubElement(
            materials, "texture", name=name, type="2d", file=name + ".png", vflip="true"
        )
        ET.SubElement(
            materials, "material", name=name, texture=name, specular="0", shininess="0"
        )
    xml.write(out / "scene.xml", encoding="utf-8")
    return out / "scene.xml"


class LibrarySim(PixelSim):
    def __init__(self):
        super().__init__(path=ROOT / "sim" / "scene.xml")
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
                np.array(
                    [self.model.material(f"story_{i}").id for i in range(24)]
                ).reshape(4, 6),
            ]
        )

    def bind(self, identities):
        self.model.geom_matid[self.plates] = self.artwork[np.asarray(identities)]


def inventory(rng, kit, count):
    wanted = rng.choice(4, size=count, replace=False) + 4 * kit
    other = rng.choice(4, size=4 - count, replace=False) + 4 * (1 - kit)
    return rng.permutation(np.r_[wanted, other]).astype(int)


def configure_foreign(env, seed, index, label):
    """Setup-only texture variation. Leave the entire requested kit intact."""
    from training.kit_unseen import patterns, spots, substitute

    art = (int(seed) << 8) | index
    generator = (patterns, spots)[index % 2]
    substitute(env, 1 - label // 6, art, generator)
    return {"generator": generator.__name__, "texture_seed": str(art)}


if __name__ == "__main__":
    print(scene())
