"""Fresh ten-layout evaluation. Policies see RGB, measured angles and a fixed command."""

import argparse
import hashlib
import importlib
import json
import secrets
from pathlib import Path

import numpy as np

from brain_act.router import Observation
from sim import CUBES, JOINTS, SCENE_PATH, Sim
from task import COMMANDS, GOALS, Goal, layout, score

NEURAL_FACTORIES = {
    "floating-v1": "brain_act.floating:load",
    "neural-v1": "brain_act.neural:load",
    "robust-v1": "brain_act.adapted:load",
    "robust-clean": "brain_act.adapted:load",
}


def neural_loader(plan):
    name = plan["distribution"]
    if name not in NEURAL_FACTORIES or plan["factory"] != NEURAL_FACTORIES[name]:
        raise ValueError("Invalid distribution and model pairing")
    module, function = NEURAL_FACTORIES[name].split(":")
    return getattr(importlib.import_module(module), function)


def lighting_plan(distribution, seed, n):
    if distribution not in ("robust-v1", "robust-clean", "floating-v1"):
        return {}
    from robust_scene import sample

    mode = "clean" if distribution == "robust-clean" else "both"
    return {"conditions": [sample(seed, i, mode) for i in range(n)]}


def apply_conditions(env, plan, index):
    if plan.get("distribution") == "floating-v1":
        from floating_scene import remove_tape

        remove_tape(env)
    if "conditions" in plan:
        from robust_scene import Rig

        Rig(env).apply(plan["conditions"][index])


ACCEPTANCE_TICKS = 5000
SETTLE_TICKS = 30


def released_and_clear(sim):
    # Score after withdrawal. The hand can close again when it is away.
    arm = sim.model.body("base").id
    boxes = {sim.model.body(name).id for name in CUBES}
    roots = sim.model.body_rootid[sim.model.geom_bodyid]
    for contact in sim.data.contact:
        a, b = roots[contact.geom]
        if (a == arm and b in boxes) or (b == arm and a in boxes):
            return False
    tip = sim.data.site("gripperframe").xpos
    center = sim.data.body("assembly_area").xpos
    return bool(tip[2] >= 0.09 and np.linalg.norm(tip[:2] - center[:2]) >= 0.10)


def final_score(sim, fruit):
    cells = [score(sim, Goal(*target, i)) for i, target in enumerate(GOALS[fruit])]
    clear = released_and_clear(sim)
    assembled = bool(sim._is_success())
    success = assembled and clear and all(row["supported"] for row in cells)
    return {
        "cells": cells,
        "sim_success": assembled,
        "withdrawn": clear,
        "success": success,
    }


def schedule(development=False):
    # A reusable comparison set, separate from training and formal acceptance.
    seed = 2**62 + 541 if development else (1 << 127) | secrets.randbits(127)
    rng = np.random.default_rng([seed, 417])
    fruits = list(COMMANDS)
    fruits.extend(rng.choice(fruits, 4, replace=False).tolist())
    rng.shuffle(fruits)
    return seed, fruits


def run_trial(sim, policy, fruit, path, ticks=ACCEPTANCE_TICKS):
    policy.reset()
    command = COMMANDS[fruit]
    lower, upper = np.array([sim.model.actuator(j).ctrlrange for j in JOINTS]).T
    poses = [sim.data.qpos.copy()]
    actions = []
    clipped = 0
    stopped = False
    while len(actions) < ticks:
        frames = sim.frames()
        q = sim.data.qpos[sim._joint_qpos].copy()
        obs = Observation(command, frames["top"].copy(), frames["wrist"].copy(), q)
        chunk = policy(obs)
        if chunk is None:
            stopped = True
            break
        chunk = np.asarray(chunk, dtype=float)
        if (
            chunk.ndim != 2
            or not len(chunk)
            or chunk.shape[1] != 6
            or not np.isfinite(chunk).all()
        ):
            raise ValueError("Invalid motor output")
        for proposed in chunk[: ticks - len(actions)]:
            control = np.clip(proposed, lower, upper)
            clipped += int(np.any(control != proposed))
            sim.step(control, render=False)
            actions.append(control)
            poses.append(sim.data.qpos.copy())
    hold = actions[-1] if actions else sim.data.ctrl[sim._actuators].copy()
    for _ in range(SETTLE_TICKS):
        sim.step(hold, render=False)
        poses.append(sim.data.qpos.copy())
    np.savez_compressed(
        path,
        action=np.asarray(actions).reshape(-1, 6),
        qpos=poses,
        command=command,
        settle=SETTLE_TICKS,
    )
    return dict(
        command=command,
        steps=len(actions),
        stopped=stopped,
        clipped_ticks=clipped,
        **final_score(sim, fruit),
    )


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def distribution_spec(name):
    """Choose only the initial layout distribution. Physics and scoring are shared."""
    if name == "scatter":
        return layout, {}
    if name == "free-v1":
        import free_layout

        return free_layout.layout, {
            "distribution": free_layout.NAME,
            "layout_sha256": checksum(Path(free_layout.__file__)),
        }
    if name == "tabletop-v1":
        import transfer_layout

        return transfer_layout.layout, {
            "distribution": transfer_layout.NAME,
            "layout_sha256": checksum(Path(transfer_layout.__file__)),
        }
    if name == "floating-v1":
        arrange, meta = distribution_spec("robust-v1")
        root = Path(__file__).parent
        return arrange, {
            **meta,
            "distribution": name,
            "marker": False,
            "center": "brain-first-frame",
            "floating_sha256": checksum(root / "brain_act" / "floating.py"),
            "scoring_sha256": checksum(root / "floating_scene.py"),
        }
    if name in ("robust-v1", "robust-clean"):
        arrange, meta = distribution_spec("neural-v1")
        root = Path(__file__).parent
        return arrange, {
            **meta,
            "distribution": name,
            "adapter_sha256": checksum(root / "brain_act" / "adapted.py"),
            "rig_sha256": checksum(root / "robust_scene.py"),
        }
    if name == "neural-v1":
        import pixel_layout
        import pixel_render

        root = Path(__file__).parent
        return pixel_layout.layout, {
            "distribution": name,
            "layout": pixel_layout.NAME,
            "layout_sha256": checksum(Path(pixel_layout.__file__)),
            "render_sha256": checksum(Path(pixel_render.__file__)),
            "trial_sha256": checksum(root / "neural_trial.py"),
            "sim_sha256": checksum(root / "sim.py"),
            "network_sha256": checksum(root / "brain_act" / "neural.py"),
            "evaluator_sha256": checksum(Path(__file__)),
            "wrist_hz": 30,
            "top_hz": 30,
            "shape": [240, 320, 3],
            "required": 7,
        }
    if name == "pixel-v1":
        import pixel_layout
        import pixel_render
        import pixel_trial

        return pixel_layout.layout, {
            "distribution": pixel_layout.NAME,
            "layout_sha256": checksum(Path(pixel_layout.__file__)),
            "render_sha256": checksum(Path(pixel_render.__file__)),
            "trial_sha256": checksum(Path(pixel_trial.__file__)),
            "wrist_hz": 30,
            "top_hz": 6,
            "shape": [240, 320, 3],
            "required": 7,
        }
    raise ValueError(f"Unknown distribution {name}")


def _neural_trial(args):
    folder, checkpoint, index = args
    plan = json.loads((folder / "plan.json").read_text())
    arrange, meta = distribution_spec(plan["distribution"])
    meta.update(
        lighting_plan(plan["distribution"], int(plan["seed"]), len(plan["fruits"]))
    )
    if any(plan[k] != v for k, v in meta.items()) or list(plan["weights"].values()) != [
        checksum(checkpoint)
    ]:
        raise ValueError("Frozen weights or protocol changed")
    import torch

    from neural_trial import run_trial as neural_run
    from pixel_render import PixelSim

    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    policy = neural_loader(plan)(checkpoint)
    env = PixelSim()
    try:
        fruit = plan["fruits"][index]
        key = arrange(env, int(plan["seed"]), index, fruit)
        apply_conditions(env, plan, index)
        result = neural_run(
            env, policy, fruit, folder / f"{index:02}.npz", plan["ticks"]
        )
        row = dict(index=index, key=key, **result)
        write(folder / f"{index:02}.json", row)
        print(index, fruit, row["steps"], row["success"], flush=True)
        return row
    finally:
        env.close()


def _neural_series(folder, checkpoint, workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    from visual_meshes import assets

    assets()
    plan = json.loads((folder / "plan.json").read_text())
    trials = []
    jobs = [(folder, checkpoint, i) for i in range(len(plan["fruits"]))]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(_neural_trial, jobs):
            trials.append(row)
            wins = sum(r["success"] for r in trials)
            complete = len(trials) == 10
            extra = {}
            if plan["distribution"] == "floating-v1":
                from floating_scene import coverage

                extra = coverage(trials)
            write(
                folder / "results.json",
                {
                    **extra,
                    "trials": trials,
                    "successes": wins,
                    "complete": complete,
                    "passed": plan["acceptance"]
                    and complete
                    and wins >= plan["required"],
                },
            )
            print("full assemblies", wins, "/", len(trials), flush=True)


def evaluate(
    factory,
    checkpoint,
    development=False,
    out=Path("runs"),
    distribution="scatter",
    workers=1,
    kit=None,
    sticker_map=None,
):
    if distribution == "unseen-stickers-v1":
        from library_series import evaluate_kits

        if not kit or not sticker_map:
            raise ValueError("Provide --kit ZIP JSON and --sticker-map LAYOUT")
        return evaluate_kits(
            factory,
            checkpoint,
            development,
            out,
            distribution,
            workers,
            kit=[*kit, sticker_map],
        )
    if sticker_map is not None:
        raise ValueError("--sticker-map requires unseen-stickers-v1")
    if distribution in (
        "unseen-full-v1",
        "unseen-partial-v1",
        "reference-fruits-v1",
        "unseen-variety-v1",
    ):
        from library_series import evaluate_kits

        return evaluate_kits(
            factory, checkpoint, development, out, distribution, workers, kit=kit
        )
    if kit:
        raise ValueError("--kit requires a registered distribution")
    if distribution in (
        "library-full-v1",
        "library-mixed-v1",
        "library-open-v1",
        "library-fruits-v1",
        "library-dogs-v1",
        "library-cross-v1",
        "library-trio-mixed-v1",
    ):
        from library_series import evaluate_kits

        return evaluate_kits(
            factory, checkpoint, development, out, distribution, workers
        )
    arrange, metadata = distribution_spec(distribution)
    trial = run_trial
    environment = Sim
    if distribution == "pixel-v1":
        from pixel_render import PixelSim
        from pixel_trial import run_trial as pixel_run

        environment, trial = PixelSim, pixel_run
    if distribution in NEURAL_FACTORIES:
        if factory != NEURAL_FACTORIES[distribution] or not checkpoint.is_file():
            raise ValueError(
                f"{distribution} requires {NEURAL_FACTORIES[distribution]} with a single checkpoint"
            )
    else:
        module, function = factory.split(":")
        policy = getattr(importlib.import_module(module), function)(checkpoint)
    seed, fruits = schedule(development)
    mode = "dev" if development else "acceptance"
    folder = out / f"{mode}-{secrets.token_hex(12)}"
    folder.mkdir(parents=True, exist_ok=False)
    files = (
        [checkpoint]
        if checkpoint.is_file()
        else sorted(f for f in checkpoint.rglob("*") if f.is_file())
    )
    if not files:
        raise ValueError("Checkpoint is empty")
    weights = {str(f.relative_to(checkpoint.parent)): checksum(f) for f in files}
    plan = dict(
        seed=str(seed),
        fruits=fruits,
        factory=factory,
        acceptance=not development,
        ticks=ACCEPTANCE_TICKS,
        scene=checksum(SCENE_PATH),
        weights=weights,
        light_render=distribution in ("pixel-v1", *NEURAL_FACTORIES),
        **lighting_plan(distribution, seed, len(fruits)),
        **metadata,
    )
    write(folder / "plan.json", plan)
    print(folder, flush=True)
    if distribution in NEURAL_FACTORIES:
        return _neural_series(folder, checkpoint, workers)
    env = environment()
    trials = []
    try:
        for index, fruit in enumerate(fruits):
            key = arrange(env, seed, index, fruit)
            result = trial(
                env, policy, fruit, folder / f"{index:02d}.npz", ACCEPTANCE_TICKS
            )
            if distribution == "tabletop-v1":
                # None can also signal refusal or failure to see a candidate.
                # Keep the original physics score, and audit STOP separately.
                terminal = getattr(policy, "decision", None)
                result["terminal_decision"] = terminal[0] if terminal else None
            trials.append(dict(index=index, key=key, **result))
            wins = sum(r["success"] for r in trials)
            complete = len(trials) == 10
            write(
                folder / "results.json",
                {
                    "trials": trials,
                    "successes": wins,
                    "complete": complete,
                    "passed": not development
                    and complete
                    and wins >= metadata.get("required", 8),
                },
            )
            print(index, fruit, result["success"], wins, "/", len(trials), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--factory", required=True, help="Local module:function loading a policy"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--development",
        action="store_true",
        help="Fixed comparison set, never counts as acceptance",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Concurrent neural-v1 episodes"
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--kit", type=Path, nargs=2, metavar=("ZIP", "JSON"))
    parser.add_argument(
        "--sticker-map",
        type=Path,
        help="Physical sticker layout in the separate sticker benchmark",
    )
    parser.add_argument(
        "--distribution",
        choices=[
            "scatter",
            "free-v1",
            "tabletop-v1",
            "pixel-v1",
            "unseen-full-v1",
            "unseen-partial-v1",
            "unseen-stickers-v1",
            "unseen-variety-v1",
            "reference-fruits-v1",
            "library-full-v1",
            "library-mixed-v1",
            "library-open-v1",
            "library-fruits-v1",
            "library-dogs-v1",
            "library-cross-v1",
            "library-trio-mixed-v1",
            *NEURAL_FACTORIES,
        ],
        default="scatter",
    )
    evaluate(**vars(parser.parse_args()))
