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
    manifest = json.loads(MANIFEST.read_text())
    dest.parent.mkdir(exist_ok=True, parents=True)
    with Image.open(atlas) as image, ZipFile(dest, "x") as archive:
        if image.size != (1536, 1024) or image.mode != "RGB":
            raise ValueError("Expect six 512 x 512 images")
        for face, (name, _) in enumerate(manifest):
            row, col = divmod(face, 3)
            for quadrant in range(4):
                dy, dx = divmod(quadrant, 2)
                x, y = (2 * col + dx) * 256, (2 * row + dy) * 256
                data = io.BytesIO()
                image.crop((x, y, x + 256, y + 256)).save(
                    data, format="JPEG", quality=96, subsampling=0
                )
                archive.writestr(ZipInfo(f"{name}{quadrant + 1}.jpg"), data.getvalue())
    print(dest, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    pack()
