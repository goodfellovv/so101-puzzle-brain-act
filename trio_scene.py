"""Private 72-face stage for fruit, story and dog cubes."""

import io
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image

from floating_scene import remove_tape
from library_scene import COMMANDS, ROOT, LibrarySim, scene
from pixel_render import PixelSim
from sim import CUBES

DOGS = ("корги", "пудель", "терьер", "далматин", "мопс", "хаски")
REQUESTS = ("корги", "пуделя", "терьера", "далматина", "мопса", "хаски")
ALL = COMMANDS + tuple(f"Собери {s}." for s in REQUESTS)
TRIO = ROOT / "trio"


def prepare_scene():
    source = ROOT / "sim" / "scene.xml"
    if not source.exists():
        source = scene()
    texture = TRIO / "textures"
    texture.mkdir(exist_ok=True, parents=True)
    links = [source.parent / "assets", *sorted(source.parent.glob("textures/*.png"))]
    if len(links) != 49:
        raise ValueError("Regenerate the two base collections")
    for p in links:
        path = TRIO / p.relative_to(source.parent)
        if not path.exists():
            path.symlink_to(p.resolve())
    xml = ET.parse(source)
    materials = xml.find("asset")
    expected = [f"{s}{i}.jpg" for i in range(1, 5) for s in DOGS]
    with ZipFile(ROOT / "dogs.zip") as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("The dogs archive must contain 24 numbered pictures")
        for idx, key in enumerate(expected):
            if archive.getinfo(key).file_size > 8_000_000:
                raise ValueError(key)
            name = f"dog_{idx}"
            with Image.open(io.BytesIO(archive.read(key))) as data:
                if data.size != (588, 588) or data.mode != "RGB":
                    raise ValueError(key)
                data.save(texture / (name + ".png"))
            ET.SubElement(
                materials,
                "texture",
                name=name,
                type="2d",
                file=name + ".png",
                vflip="true",
            )
            ET.SubElement(
                materials,
                "material",
                name=name,
                texture=name,
                specular="0",
                shininess="0",
            )
    xml.write(TRIO / "scene.xml", encoding="utf-8")
    return TRIO / "scene.xml"


class TrioSim(LibrarySim):
    def __init__(self):
        PixelSim.__init__(self, path=TRIO / "scene.xml")
        remove_tape(self)
        self.plates = np.array(
            [
                [self.model.geom(f"{cube}_face_{face}").id for face in range(6)]
                for cube in CUBES
            ]
        )
        art = [self.model.geom_matid[self.plates]]
        for kind in ("story", "dog"):
            art.append(
                np.array(
                    [self.model.material(f"{kind}_{i}").id for i in range(24)]
                ).reshape(4, 6)
            )
        self.artwork = np.vstack(art)


def mix(rng, kit, count):
    desired = rng.choice(4, size=count, replace=False) + 4 * kit
    other = rng.choice(
        np.flatnonzero(np.arange(12) // 4 != kit), size=4 - count, replace=False
    )
    return rng.permutation(np.r_[desired, other]).astype(int)


if __name__ == "__main__":
    print(prepare_scene())
