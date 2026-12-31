"""Small training scenes with randomized print collections and no user pictures."""

import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from floating_scene import remove_tape
from library_scene import ROOT, LibrarySim
from pixel_render import PixelSim
from sim import CUBES
from training.kit_unseen import patterns, spots, substitute


def art(seed, face, side):
    # The orientation of the simulator texture buffer is bottom up.
    rng = np.random.default_rng([seed, face, 8752])
    a, b = patterns(seed, face, side), spots(seed, face, side)
    weight = rng.uniform(0.55, 0.95)
    main, other = (a, b) if (seed + face) % 2 else (b, a)
    colour = (weight * main + (1 - weight) * other).astype(np.uint8)
    for tile in colour:
        for _ in range(10):
            x, y = rng.integers(0, side, size=2)
            w, h = rng.integers(3, side // 3, size=2)
            tile[x : x + w, y : y + h] = rng.integers(12, 249, size=3, dtype=np.uint8)
    return colour


def printed(seed):
    raw = np.stack([art(seed, i, 128)[:, ::-1] for i in range(6)], axis=1)
    prints = [
        np.array(Image.fromarray(x).resize((16, 16)))
        for x in raw.reshape(-1, 128, 128, 3)
    ]
    return torch.tensor(np.stack(prints)).permute(0, 3, 1, 2).float() / 127.5 - 1


class TrainingSim(LibrarySim):
    def __init__(self):
        # Only the XML layout is needed. Replace every print with a small buffer.
        source = ROOT / "sim"
        xml = ET.parse(source / "scene.xml")
        for t in xml.find("asset").findall("texture"):
            if t.get("file"):
                t.attrib.pop("file")
                t.attrib.pop("vflip", None)
                t.attrib.update(builtin="flat", width="128", height="128")
        with TemporaryDirectory() as path:
            local = Path(path)
            (local / "assets").symlink_to((source / "assets").resolve())
            xml.write(local / "scene.xml", encoding="utf-8")
            PixelSim.__init__(self, path=local / "scene.xml")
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

    def register(self, kit, seed):
        substitute(self, kit, seed, art)
        return printed(seed)
