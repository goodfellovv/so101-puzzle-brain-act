"""Render one SO-101 observation with a fruit goal for the simulator's scorer."""

import argparse
import json
from pathlib import Path

from PIL import Image

from sim import CUBES, KEYFRAMES, SCENE_PATH, Sim


def fruit_goals():
    """Read the scene's quadrant numbers and face indices in top camera order."""
    mapping = json.loads(SCENE_PATH.with_name("mapping.json").read_text(encoding="utf-8"))
    goals = {}
    for texture, photo in mapping.items():
        _, cube, _, face = Path(texture).stem.split("_")
        stem = Path(photo).stem
        rows = goals.setdefault(stem[:-1], [None] * len(CUBES))
        cell = int(stem[-1]) - 1
        if not 0 <= cell < len(CUBES) or rows[cell] is not None:
            raise ValueError(f"Invalid quadrant in {photo}")
        rows[cell] = (int(cube), int(face), 0.0)
    for name, rows in goals.items():
        if {row[0] for row in rows if row} != set(range(len(CUBES))):
            raise ValueError(f"Incomplete cube mapping for {name}")
    return goals


def main():
    goals = fruit_goals()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fruit", choices=sorted(goals), default="яблоко")
    parser.add_argument("--layout", choices=KEYFRAMES, default=KEYFRAMES[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/preview"))
    args = parser.parse_args()
    sim = Sim()
    try:
        sim.reset(keyframe=args.layout, goal=goals[args.fruit])
        frames, joints, _ = sim.step(sim.data.ctrl.copy())
        args.output.mkdir(parents=True, exist_ok=True)
        for camera, frame in frames.items():
            path = args.output / f"{camera}.png"
            Image.fromarray(frame).save(path)
            print(path, frame.shape)
        print(args.fruit, args.layout, "joint positions (rad)", joints)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
