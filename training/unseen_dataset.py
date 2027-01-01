"""Install the published, checksummed training archives with the Python standard library."""

import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZipFile

PACKS = {
    "fragments": "5a2b0c03707dfb58e934b2f09fec7930441dce5efa722a424136ccdb45b5553e",
    "comparison": "523e8f6184e436907d55acb09be64b03cbbe3b0361bfa2c37856d7f6c946e8f2",
    "resistance": "7d9774052b12337e05d657d3f225adcb97edeea809033a60125473172ccfcee1",
    "boundary": "cfa42a1f083f1f5a427741327f5634885e69986dc90f9287babf3eb271e4bd8e",
    "focus": "d1284fcb054e5f06b3487839570ffc4f54d16163b753d0ca4a2b6515eb9643c4",
    "print": "ffac725d961417c7b6a891557a4385be312a0fb9123d27d0bca6d93a7a7753c6",
    "quadrants": "7931b4c26de3271c67aaebaa992cd5afac7cf88535d813ff8f2b75232c389342",
    "skill": "8d64a69b07d66ee85b97e6195c4b6ce98311dcc58298871b0474acba0d5cac0f",
    "visual": "6498e80cf4268fb863cbd78a5feaca8f5cf1e27c063c2d09a90a3037af479cd6",
}


def digest(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def install(src, dest, kind):
    archive = src / f"SO101-{kind}-training.zip"
    base = dest.resolve()
    with archive.open("rb") as f:
        if digest(f) != PACKS[kind]:
            raise ValueError(f"Unrecognized archive {archive}")
        f.seek(0)
        created = identical = 0
        with ZipFile(f) as z:
            for item in z.infolist():
                if item.filename == "README.md":
                    continue
                out = base / item.filename
                if out.resolve() != out or not out.is_relative_to(base):
                    raise ValueError(out)
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as source:
                    if out.exists():
                        with out.open("rb") as existing:
                            if digest(existing) != digest(source):
                                raise FileExistsError(out)
                        identical += 1
                        continue
                    with out.open("xb") as target:
                        shutil.copyfileobj(source, target)
                    created += 1
    print(kind, "created", created, "verified", identical, flush=True)
    return created, identical


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("--dest", type=Path, default=Path("."))
    p.add_argument("--sets", nargs="+", choices=list(PACKS), default=list(PACKS))
    args = p.parse_args()
    for name in args.sets:
        install(args.src, args.dest, name)
