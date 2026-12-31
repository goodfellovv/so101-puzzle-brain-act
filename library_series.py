"""Fresh evaluation of complete kits and unrelated substitutes in separate series."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from evaluate import checksum, write

DISTRIBUTIONS = (
    "library-full-v1",
    "library-mixed-v1",
    "library-open-v1",
    "library-fruits-v1",
)
FULL = ("library-full-v1", "library-fruits-v1")
WEIGHTS = "brain_act.kit:load"
CATALOGUE = Path("data/library/tales.zip")
SCENE = Path("data/library/sim/scene.xml")


def cases(seed, distribution):
    rng = np.random.default_rng([seed, 5621])
    if distribution not in DISTRIBUTIONS:
        raise ValueError(distribution)
    labels = (
        np.r_[np.arange(6), 6 + rng.choice(6, 4, replace=False)]
        if distribution == "library-fruits-v1"
        else np.r_[np.arange(6, 12), rng.choice(6, 4, replace=False)]
    )
    rng.shuffle(labels)
    counts = (
        np.full(10, 4)
        if distribution in FULL
        else rng.permutation([0, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    )
    return [[int(a), int(b)] for a, b in zip(labels, counts, strict=True)]


def frozen(checkpoint):
    files = [checkpoint, CATALOGUE, SCENE, *sorted(SCENE.parent.glob("textures/*.png"))]
    if len(files) != 51:
        raise ValueError("Prepare both kits with python -m library_scene")
    files.extend(sorted(Path("brain_act").glob("*.py")))
    files.extend(
        Path(name)
        for name in (
            "library_series.py",
            "library_trial.py",
            "library_scene.py",
            "evaluate.py",
            "neural_trial.py",
            "sim.py",
            "task.py",
            "robust_scene.py",
            "training/closed_mount.py",
            "pixel_render.py",
            "pixel_layout.py",
            "floating_scene.py",
            "training/kit_data.py",
            "training/kit_unseen.py",
            "visual_meshes.py",
            "transfer_layout.py",
        )
    )
    return {str(p): checksum(p) for p in files}


def run(args):
    folder, checkpoint, i = args
    plan = json.loads((folder / "plan.json").read_text())
    seed = int(plan["seed"])
    jobs = cases(seed, plan["distribution"])
    if (
        plan["frozen"] != frozen(checkpoint)
        or jobs != plan["cases"]
        or plan["factory"] != WEIGHTS
    ):
        raise ValueError("Frozen weights, textures or schedule differ")
    meta = folder / f"{i:02}.json"
    trace = meta.with_suffix(".npz")
    if meta.exists():
        saved = json.loads(meta.read_text())
        if (saved["seed"], saved["index"], saved["label"], saved["count"]) != (
            seed,
            i,
            *jobs[i],
        ) or saved["trace_sha256"] != checksum(trace):
            raise ValueError(f"Existing log does not match trial {i}")
        return saved
    from library_trial import episode

    result = episode(
        checkpoint,
        folder,
        seed,
        i,
        *jobs[i],
        verbose=False,
        foreign=plan["distribution"] == "library-open-v1",
    )
    return result


def evaluate_kits(factory, checkpoint, development, out, distribution, workers):
    if factory != WEIGHTS or not checkpoint.is_file():
        raise ValueError(f"{WEIGHTS} and one state dictionary required")
    seed = 754386 if development else (1 << 127) | secrets.randbits(127)
    jobs = cases(seed, distribution)
    mode = "dev" if development else "acceptance"
    folder = out / f"{mode}-{distribution}-{secrets.token_hex(8)}"
    plan = {
        "distribution": distribution,
        "seed": str(seed),
        "factory": factory,
        "acceptance": not development,
        "cases": jobs,
        "frozen": frozen(checkpoint),
        "ticks": 5000,
        "settle": 30,
        "required": 8,
    }
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "plan.json", plan)
    print(folder, "seed", seed, flush=True)
    return finish(folder, checkpoint, workers)


def finish(folder, checkpoint, workers):
    plan = json.loads((folder / "plan.json").read_text())
    jobs = cases(int(plan["seed"]), plan["distribution"])
    if (
        jobs != plan["cases"]
        or plan["ticks"] != 5000
        or plan["settle"] != 30
        or plan["required"] != 8
    ):
        raise ValueError("Invalid plan")
    development = not plan["acceptance"]
    trials = []
    with ProcessPoolExecutor(
        workers, mp_context=get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        for result in pool.map(
            run, [(folder, checkpoint, i) for i in range(len(jobs))]
        ):
            trials.append(result)
            correct = sum(
                r["number"] == r["count"] and r["predicted"] == r["available"]
                for r in trials
            )
            passed = sum(r["success"] for r in trials)
            full = sum(r["success"] and r["count"] == 4 for r in trials)
            complete = len(trials) == len(jobs)
            write(
                folder / "results.json",
                {
                    "trials": trials,
                    "successes": passed,
                    "correct_inventory": correct,
                    "full_assemblies": full,
                    "complete": complete,
                    "passed": complete
                    and not development
                    and passed >= plan["required"],
                },
            )
            print(
                "tasks",
                passed,
                "inventory",
                correct,
                "full assemblies",
                full,
                "of",
                len(trials),
                flush=True,
            )
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Resume an interrupted, frozen series."
    )
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    finish(args.resume, args.checkpoint, args.workers)
