"""Fresh evaluation of complete kits and unrelated substitutes in separate series."""

import argparse
import json
import secrets
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_all_start_methods, get_context, set_forkserver_preload
from pathlib import Path

import numpy as np

from evaluate import checksum, write

UNSEEN = ("unseen-full-v1", "unseen-partial-v1")
FRUITS = "reference-fruits-v1"
STICKERS = "unseen-stickers-v1"
VARIETY = "unseen-variety-v1"
REGISTERED = (*UNSEEN, FRUITS, STICKERS, VARIETY)
BOXES = (
    "birds",
    "forest",
    "garden",
    "islands",
    "kitchen",
    "music",
    "ocean",
    "toys",
    "transport",
    "zoo",
)
PRINTS = {"kitchen": "u334/layout.json", "islands": "u343/islands.json"}
REFERENCE = "reference_policy:load"
CROSS = "library-cross-v1"
TRIO_DISTRIBUTIONS = ("library-dogs-v1", "library-trio-mixed-v1", CROSS)
DISTRIBUTIONS = (
    *TRIO_DISTRIBUTIONS,
    "library-full-v1",
    "library-mixed-v1",
    "library-open-v1",
    "library-fruits-v1",
)
FULL = ("library-full-v1", "library-fruits-v1", "library-dogs-v1", CROSS)
WEIGHTS = "brain_act.kit:load"
CATALOGUE = Path("data/library/tales.zip")
SCENE = Path("data/library/sim/scene.xml")


def variety_kits(seed):
    """Fixed ten public boxes. Only the simulator and scorer see this order."""
    docs = Path("experiments/unseen")
    order = np.random.default_rng([seed, 352]).permutation(len(BOXES))
    for j in order:
        name = BOXES[j]
        kit = (Path(f"data/unseen/{name}.zip"), docs / f"cards/{name}.json")
        if name in PRINTS:
            kit += (docs / PRINTS[name],)
        yield kit


def variety_files(seed):
    return [p for kit in variety_kits(seed) for p in kit]


def kit_at(plan, index):
    items = list(map(Path, plan["kit"]))
    if plan["distribution"] != VARIETY:
        return tuple(items)
    seed = int(plan["seed"])
    if items != variety_files(seed) or plan["cases"] != cases(seed, VARIETY):
        raise ValueError("Mixed-box schedule does not match the recorded seed")
    if type(index) is not int or index not in range(len(BOXES)):
        raise ValueError("Provide the recorded episode index")
    return list(variety_kits(seed))[index]


def cases(seed, distribution):
    if distribution in (STICKERS, VARIETY):
        return cases(seed, UNSEEN[0])
    if distribution == FRUITS:
        # Use the public full-kit schedule with the fruit collection.
        return [[face - 12, n] for face, n in cases(seed, UNSEEN[0])]
    rng = np.random.default_rng([seed, 5621])
    if distribution in UNSEEN:
        requested = np.r_[np.arange(12, 18), 12 + rng.choice(6, 4, replace=False)]
        rng.shuffle(requested)
        counts = (
            np.full(10, 4)
            if distribution == UNSEEN[0]
            else rng.permutation([0, 0, 1, 1, 2, 2, 2, 3, 3, 3])
        )
        return [[int(a), int(b)] for a, b in zip(requested, counts, strict=True)]
    if distribution not in DISTRIBUTIONS:
        raise ValueError(distribution)
    if distribution == CROSS:
        labels = np.r_[np.arange(6), 12 + rng.choice(6, 4, replace=False)]
        rng.shuffle(labels)
        return [[int(label), 4] for label in labels]
    labels = (
        np.r_[np.arange(6), 6 + rng.choice(6, 4, replace=False)]
        if distribution == "library-fruits-v1"
        else np.r_[np.arange(6, 12), rng.choice(6, 4, replace=False)]
    )
    if distribution in TRIO_DISTRIBUTIONS:
        labels = np.r_[
            np.arange(12, 18),
            rng.choice(6, 2, replace=False),
            6 + rng.choice(6, 2, replace=False),
        ]
    rng.shuffle(labels)
    counts = (
        np.full(10, 4)
        if distribution in FULL
        else rng.permutation([0, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    )
    return [[int(a), int(b)] for a, b in zip(labels, counts, strict=True)]


def frozen(checkpoint, distribution=None, kit=None):
    if distribution in REGISTERED:
        if distribution == VARIETY:
            from sticker_registration import validate

            if not kit or sorted(map(Path, kit)) != sorted(variety_files(0)):
                raise ValueError("Ten complete public kits required")
            for box in variety_kits(0):
                if len(box) == 3:
                    validate(json.loads(box[2].read_text()))
        elif not kit or len(kit) != (3 if distribution == STICKERS else 2):
            raise ValueError("Provide the complete registered kit")
        if distribution == STICKERS:
            from sticker_registration import validate

            validate(json.loads(Path(kit[2]).read_text()))
        files = [
            checkpoint,
            *map(Path, kit),
            Path("scene/scene.xml"),
            Path("scene/assets/so101/arm.xml"),
            *sorted(Path("scene").glob("textures/*.png")),
            *sorted(Path("scene").rglob("*.stl")),
            *map(
                Path,
                (
                    "trio_scene.py",
                    "reference_setup.py",
                    "reference_scene.py",
                    "reference_protocol.py",
                    "reference_rollout.py",
                    "training/trio_sources.py",
                    "unseen_setup.py",
                ),
            ),
        ]
    else:
        files = [
            checkpoint,
            CATALOGUE,
            SCENE,
            *sorted(SCENE.parent.glob("textures/*.png")),
        ]
        if len(files) != 51:
            raise ValueError("Prepare both kits with python -m library_scene")
    if distribution in TRIO_DISTRIBUTIONS:
        folder = Path("data/library/trio")
        textures = sorted(folder.glob("textures/*.png"))
        if len(textures) != 72:
            raise ValueError("Run python -m trio_scene before evaluation")
        files.extend(
            [
                Path("trio_scene.py"),
                Path("data/library/dogs.zip"),
                folder / "scene.xml",
                *textures,
            ]
        )
    if distribution in (STICKERS, VARIETY):
        files.append(Path("sticker_registration.py"))
    files.extend(sorted(Path("brain_act").glob("*.py")))
    files.extend(
        Path(name)
        for name in (
            "grip_fusion.py",
            "reference_policy.py",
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
    registered = plan["distribution"] in REGISTERED
    kit = tuple(map(Path, plan.get("kit", [])))
    jobs = cases(seed, plan["distribution"])
    if (
        plan["frozen"] != frozen(checkpoint, plan["distribution"], kit)
        or jobs != plan["cases"]
        or plan["factory"] != (REFERENCE if registered else WEIGHTS)
    ):
        raise ValueError("Frozen weights, textures or schedule differ")
    if plan["distribution"] == VARIETY:
        kit_at(plan, i)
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
    if registered:
        from reference_rollout import episode as registered

        return registered(i, folder, protocol(plan, checkpoint, i), verbose=False)
    from library_trial import episode

    result = episode(
        checkpoint,
        folder,
        seed,
        i,
        *jobs[i],
        verbose=False,
        foreign=plan["distribution"] == "library-open-v1",
        trio=plan["distribution"] in TRIO_DISTRIBUTIONS,
    )
    return result


def protocol(plan, checkpoint, index=None):
    from reference_protocol import Protocol
    from reference_scene import commands

    kit = kit_at(plan, index)
    labels = commands(*kit)
    return Protocol(
        int(plan["seed"]),
        checkpoint,
        plan["frozen"][str(checkpoint)],
        labels,
        tuple(tuple(r) for r in plan["cases"]),
        kit,
        public=True,
    )


def evaluate_kits(
    factory, checkpoint, development, out, distribution, workers, kit=None
):
    expected = REFERENCE if distribution in REGISTERED else WEIGHTS
    if factory != expected or not checkpoint.is_file():
        raise ValueError(f"{expected} and one state dictionary required")
    if distribution == VARIETY:
        if kit is not None:
            raise ValueError("Mixed-box benchmark takes no manual artwork selection")
        # Check the canonical files before drawing the order and cases.
        files = frozen(checkpoint, distribution, variety_files(0))
    else:
        if distribution in REGISTERED and not kit:
            raise ValueError("Pass --kit ZIP JSON")
        files = frozen(checkpoint, distribution, kit)
    seed = 754386 if development else (1 << 127) | secrets.randbits(127)
    if distribution == VARIETY:
        kit = variety_files(seed)
    jobs = cases(seed, distribution)
    mode = "dev" if development else "acceptance"
    folder = out / f"{mode}-{distribution}-{secrets.token_hex(8)}"
    plan = {
        "distribution": distribution,
        "seed": str(seed),
        "factory": factory,
        "acceptance": not development,
        "cases": jobs,
        "frozen": files,
        **({"kit": list(map(str, kit))} if kit else {}),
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
    # Share read-only Python imports on low-memory hosts. The server never
    # builds a GL context, simulator or policy. Every trial runs in a new child.
    method = "spawn"
    if workers > 1 and "forkserver" in get_all_start_methods():
        set_forkserver_preload(["library_trial"])
        method = "forkserver"
    with ProcessPoolExecutor(
        workers, mp_context=get_context(method), max_tasks_per_child=1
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
