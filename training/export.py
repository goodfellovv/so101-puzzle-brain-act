"""Package the source subset and the additional training records, excluding all evaluation runs."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from training.demonstrations import ARCHIVE, clean


def export():
    dest = Path("outputs/dataset")
    (dest / "sources").mkdir(exist_ok=True, parents=True)
    split = {"probe": [], "train": []}
    with ZipFile(ARCHIVE) as src, ZipFile(dest / "sources/teacher.zip", "w") as out:
        for i, ep in enumerate(clean()):
            key = "data/teacher/" + ep["name"] + ".npz"
            out.writestr(key, src.read(key))
            split["probe" if i < 4 else "train"].append(key)
    (dest / "split.json").write_text(json.dumps(split, indent=2))
    print({k: len(v) for k, v in split.items()})
    if not Path("data/grips").exists():
        return
    with ZipFile(dest / "sources/skills.zip", "w", compression=ZIP_DEFLATED) as out:
        data = Path("data")
        for name in [
            "D040",
            "D048",
            "roll0",
            "roll8",
            "roll-dagger",
            "place0",
            "place8",
        ]:
            out.write(data / (name + ".npz"))
        for i in range(6):
            out.write(data / "top" / f"{i}.npz")
        for fname in sorted((data / "grips").glob("*.npz")):
            out.write(fname)
        with out.open("data/returns.npz", "w") as f:
            np.savez(f, results=np.load(data / "returns.npz")["results"][:220])


if __name__ == "__main__":
    export()
