"""Pack a 3x2 atlas once using the same part ordering as the private JPEG sets."""

import argparse
from pathlib import Path

from training.vegetables import pack_sheet

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    pack_sheet(a.manifest.with_suffix(".png"), a.manifest, a.archive)
