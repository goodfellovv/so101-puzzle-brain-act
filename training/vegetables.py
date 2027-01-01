"""Pack a 3 x 2 test atlas into 6 faces x 4 quadrants in standard archive order."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from PIL import Image

MANIFEST = Path("experiments/library/cards/vegetables.json")
ARCHIVE = Path("data/library/vegetables.zip")
IMAGE = "2a36e908f3ccbed7653d161e747c9bd2378c7f773182a08edcc6e452b17d5b8a"


def pack(dest=ARCHIVE):
    atlas = MANIFEST.with_suffix(".png")
    if hashlib.sha256(atlas.read_bytes()).hexdigest() != IMAGE:
        raise ValueError("Changed test illustrations")
    pack_sheet(atlas, MANIFEST, dest)


def pack_sheet(atlas, card, dest):
    manifest = json.loads(card.read_text())
    dest.parent.mkdir(exist_ok=True, parents=True)
    with Image.open(atlas) as image, ZipFile(dest, "x") as archive:
        width, height = image.size
        if width * 2 != height * 3 or width % 6 or len(manifest) != 6:
            raise ValueError("Expect six equal square pictures arranged 3 by 2")
        side = width // 6
        if not 64 <= side <= 2048:
            raise ValueError("Invalid printed tile size")
        image = image.convert("RGB")
        for face, (name, _) in enumerate(manifest):
            row, col = divmod(face, 3)
            for quadrant in range(4):
                dy, dx = divmod(quadrant, 2)
                x, y = (2 * col + dx) * side, (2 * row + dy) * side
                data = io.BytesIO()
                image.crop((x, y, x + side, y + side)).save(
                    data, format="JPEG", quality=96, subsampling=0
                )
                archive.writestr(ZipInfo(f"{name}{quadrant + 1}.jpg"), data.getvalue())
    print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    pack()
