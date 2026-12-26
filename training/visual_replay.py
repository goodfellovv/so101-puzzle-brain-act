"""Verify the V03 development records separately from the acceptance evaluator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from evaluate import NEURAL_FACTORIES
from pixel_layout import layout
from sim import Sim
from training.visual_fetch import install
from verify_neural import replay, repredict


def main():
    install(media=True)
    weights = Path("checkpoints/closed/visual.pt")
    output = Path("outputs/visual/replay.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = []
        with ZipFile("downloads/SO101-Visual-V03.zip") as archive:
            for i in range(2):
                rows.append(json.loads(archive.read(f"{i:02}.json")))
                name = f"{i:02}.npz"
                (folder / name).write_bytes(archive.read(name))
        fruits = ["вишня", "яблоко"]
        sim = Sim(render=False)
        wins = 0
        try:
            for i, row in enumerate(rows):
                with np.load(folder / f"{i:02}.npz") as log:
                    wins += replay(sim, layout, 916205, fruits[i], i, row, log)
        finally:
            sim.close()
        # The first rollout has zero translational displacement of both cameras.
        # The standard verifier supports its recorded tilt and lighting.
        plan = {
            "distribution": "floating-v1",
            "factory": NEURAL_FACTORIES["floating-v1"],
            "seed": 916205,
            "fruits": fruits,
            "conditions": [row["conditions"] for row in rows],
        }
        check = repredict(folder, plan, weights, 121)
        result = {"verified_physics": wins, "predicted_again": check}
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print("recomputed", check["predictions"], "controller ticks", output)


if __name__ == "__main__":
    main()
