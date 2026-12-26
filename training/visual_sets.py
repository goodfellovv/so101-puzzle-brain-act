"""Positive list of development sets. Never discover other collections on disk."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

SIZE = 24
ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ("fruit", "vegetables", "dogs")
FRUIT = {"train": (0, 1, 2, 3), "validation": (4,)}
PROBE = 5


def rgb(image, width):
    a = image.convert("RGB").resize((width, width), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(a)).permute(2, 0, 1)


def fruit(face):
    parts = []
    for cube in range(4):
        path = ROOT / "scene" / "textures" / f"cube_{cube}_face_{face}.png"
        with Image.open(path) as image:
            parts.append(rgb(image, SIZE))
    return torch.stack(parts)


def photo(path):
    # Training only. Each source is an upright square of four assembled faces.
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.width != image.height or image.width < 2 * SIZE:
            raise ValueError(f"Expected a square at least {2 * SIZE}px across: {path}")
        full = rgb(image, 2 * SIZE)
    return (
        full.reshape(3, 2, SIZE, 2, SIZE)
        .permute(1, 3, 0, 2, 4)
        .reshape(4, 3, SIZE, SIZE)
    )


def development(names=("fruit",), root=ROOT / "data" / "visual"):
    if not names or len(names) != len(set(names)) or set(names) - set(DEVELOPMENT):
        raise ValueError(f"Select distinct development collections from {DEVELOPMENT}")
    seen, batches = {}, {}
    for split, indices in FRUIT.items():
        items = []
        for name in names:
            if name == "fruit":
                entries = [(f"fruit/{i}", fruit(i)) for i in indices]
            else:
                folder = root / name / split
                if folder.resolve() != root.resolve() / name / split:
                    raise ValueError("External dataset link")
                entries = [
                    (f"{name}/{split}/{path.name}", photo(path))
                    for path in sorted(folder.iterdir())
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                    and path.is_file()
                    and not path.is_symlink()
                ]
            if not entries:
                raise ValueError(f"Empty {name}/{split}")
            for key, tiles in entries:
                digest = sha256(tiles.numpy().tobytes()).hexdigest()
                if digest in seen:
                    raise ValueError(f"Repeated artwork: {key} and {seen[digest]}")
                seen[digest] = key
                items.append(tiles)
        batches[split] = torch.stack(items).float() / 255
    return batches["train"], batches["validation"], seen
