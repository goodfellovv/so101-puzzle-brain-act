"""Install immutable RGB-policy artifacts. Existing local weights are checked first."""

import argparse

from training.auto_fetch import BASE, NAME, get

REVISION = "25a6340470b1e983791375fbd75f8e818554a2a6"
ROOT = f"{BASE}{NAME}/resolve/{REVISION}/visual"
POLICY = "b18c29db10518c01a9adb23d4dfebe10cfd3441c0c1051520b935a283aaa9b67"
TILES = "fa92ec452e692b212aee18eecfdb4ac664efce93b6f1cc5b7d076b53c68766d2"
CAMERA = "ed4176e805f953ea677eb0a4cdefcaaf87305d63195765b2099cc01ea4f95001"
VIDEO = "c74058fc3c571f47717a69fe27fd29bdd5a9eafe6641c9d0e15479f084fde686"
TRACE = "33e5e575489125f279769c2d54a9d541f44d022f31b9f8d1b65a4c2ac8b25016"


def install(media=False):
    get(f"{ROOT}/visual.pt", "checkpoints/closed/visual.pt", POLICY)
    get(f"{ROOT}/turns.pt", "checkpoints/visual/turns.pt", TILES)
    get(f"{ROOT}/contrast.pt", "checkpoints/visual/contrast.pt", CAMERA)
    if media:
        for ext, digest in [("mp4", VIDEO), ("zip", TRACE)]:
            name = f"SO101-Visual-V03.{ext}"
            get(f"{ROOT}/{name}", f"downloads/{name}", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--media", action="store_true")
    install(parser.parse_args().media)
