"""Install immutable public artifacts in a fresh clone. Never overwrite local experiments."""

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = "https://huggingface.co/"
NAME = "goodfellovv/so101-puzzle-brain-act"
MODEL = BASE + NAME + "/resolve/3be395f556b08ebd0202f74e5ab562684240f8a1/autonomous"
DATA = (
    BASE + "datasets/" + NAME + "-data/resolve/d8dd0a5f6eebbd38105f5409617a167dcf7b0776"
)
TEACHER = (
    BASE + NAME + "/resolve/c514dfc22ba63c156e5d8ab6eb1c4c55abede7ca/floating/policy.pt"
)


def get(url, path, sha):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise FileExistsError(f"Different content at {path}, refusing to overwrite")
        return path
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / "download"
        subprocess.run(
            ["curl", "-q", "--retry", "3", "-fsSL", url, "-o", str(target)], check=True
        )
        with target.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"SHA256 mismatch for {url}")
        path.hardlink_to(target)
    print("verified", path, flush=True)
    return path


def unpack(archive, names):
    with zipfile.ZipFile(archive) as z:
        for name in names:
            data = z.read(name)
            path = Path(name)
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(f"Different content at {name}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)


def install(training=False):
    folder = Path("checkpoints/autonomous")
    sums = get(
        MODEL + "/SHA256SUMS",
        folder / "SHA256SUMS.3be395f5",
        "3b9beba6a1936ce8968f50a5e0cfc64052723c57af872ac9b1cc52a6f84cb842",
    )
    for row in sums.read_text().splitlines():
        sha, name = row.split()
        if name.endswith(".pt") and Path(name).name == name:
            get(MODEL + "/" + name, folder / name, sha)
    if not training:
        return
    get(
        TEACHER,
        "checkpoints/float/policy.pt",
        "ac39353cb7843c9ee803b2d95631bc2f0c68137472459541f348e7e0a2c02cf7",
    )
    get(
        DATA + "/autonomous/D040.npz",
        "data/D040.npz",
        "45c4476f7a535d443ff144fbc7b942e07809956b492b44b02f9ed7e07da4d5eb",
    )
    get(
        DATA + "/autonomous/identity.pt",
        "data/autonomous/identity.pt",
        "5c0aeee14c656fc7f154737bba9dd03d5a1e531b0695993a215ea7fd0f7ab26c",
    )
    with TemporaryDirectory() as tmp:
        demos = get(
            DATA + "/autonomous/grasp-training.zip",
            Path(tmp) / "grasp.zip",
            "a3331eac3cb46b81ce0b3a64cacec292c30fb72a74360c78c9eb1b75e40b2aa6",
        )
        unpack(
            demos,
            [f"data/autonomous/demo{i}.npy" for i in range(8)]
            + ["data/hierarchy/motor1.npz"],
        )
        seq = get(
            DATA + "/floating/sequence.zip",
            Path(tmp) / "sequence.zip",
            "a5a1a1e7af8844e8ead55231b5530b6afebbf53127cecac1f91b8dcd65c75ca3",
        )
        unpack(
            seq,
            [
                f"data/float/{part}.npy"
                for part in ("chains", "shrink_old", "shrink_new")
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--training", action="store_true")
    install(**vars(p.parse_args()))
