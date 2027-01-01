"""Five registered kits in one policy, including independent changes to the arm mount."""

import argparse
import json
import secrets
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import text_input
from evaluate import checksum, write
from library_scene import COMMANDS
from library_trial import KitTask
from neural_trial import run_trial
from reference_policy import build, load
from sim import CELL_CENTERS, CUBES, Sim
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_sources import TrainingSim
from training.unseen_grip_data import MODELS
from training.unseen_mixed import CARDS, encode_image, tiles
from training.unseen_modulation_check import U191
from training.unseen_start import configure
from training.unseen_texture import read
from unseen_catalogue import compile_cards
from verify_neural import replay

FOLDER = Path("outputs/unseen/u207")
WEIGHTS = MODELS / "u207.pt"
BASE = MODELS / "u191-package.pt"
LABELS = ["Фрукты", "Сказки", "Овощи", "Собаки", "Игрушки"]
KITS = [
    *CARDS,
    (Path("data/unseen/toys.zip"), Path("experiments/unseen/cards/toys.json")),
]
KEY = "mount-five-v1"


def names():
    return COMMANDS + tuple(c for _, p in KITS for _, c in json.loads(p.read_text()))


def schedule(seed):
    rng = np.random.default_rng([seed, 207])
    return np.stack([rng.permutation(5), rng.permutation(6)[:5]], 1).tolist()


def cards():
    return [tiles(k, KITS) for k in range(5)]


def specification(seed):
    sources = [
        "data/library/sim/scene.xml",
        "scene/assets/so101/arm.xml",
        "evaluate.py",
        "library_trial.py",
        "library_scene.py",
        "neural_trial.py",
        "pixel_layout.py",
        "pixel_render.py",
        "reference_policy.py",
        "robust_scene.py",
        "sim.py",
        "task.py",
        "training/closed_mount.py",
        "training/unseen_mixed.py",
        "training/unseen_start.py",
        "training/unseen_five.py",
        "training/kit_unseen.py",
        "training/trio_sources.py",
        "verify_neural.py",
        "unseen_catalogue.py",
        "unseen_setup.py",
        *(str(p) for p in sorted(Path("brain_act").glob("*.py"))),
        *(str(p) for _, p in KITS),
    ]
    return {
        "seed": str(seed),
        "cases": schedule(seed),
        "ticks": 5000,
        "required": 4,
        "package": checksum(BASE),
        "weights": checksum(WEIGHTS),
        "textures": [encode_image(v) for v in cards()],
        "files": {path: checksum(Path(path)) for path in sources},
    }


@torch.inference_mode()
def prepare_plan():
    assert checksum(BASE) == U191
    if not WEIGHTS.is_file():
        model = compile_cards(read(BASE), KITS)
        policy = build(model)
        vocab = torch.cat([text_input(name) for name in names()])
        assert torch.equal(
            policy.brain.instruction(vocab / 128).argmax(-1), torch.arange(30)
        )
        assert policy.act.memory.size(0) == 5
        torch.save(model, WEIGHTS)
        del policy, model
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "plan.json"
    if not path.exists():
        write(path, specification(secrets.randbits(128)))
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        pictures = cards()
        plan = get_plan()
        print("weights", plan["weights"], "seed", plan["seed"])
        for i, case in enumerate(plan["cases"]):
            trial = ShiftedKit(int(plan["seed"]), i, case)
            info = trial.setup(env, rig, pictures)
            print(
                i,
                trial.command,
                "base mm",
                info["base_mm"],
                "yaw",
                info["yaw_deg"],
                flush=True,
            )
    finally:
        env.close()


def get_plan():
    plan = json.loads((FOLDER / "plan.json").read_text())
    assert plan == specification(int(plan["seed"]))
    return plan


class ShiftedKit(KitTask):
    def __init__(self, seed, index, case):
        self.kit, self.face = case
        self.command = names()[6 * self.kit + self.face]
        self.seed = seed
        self.index = index
        self.slots = np.random.default_rng([seed, index, 2071]).permutation(4)
        self.ids = self.kit * 4 + self.slots

    def setup(self, env, rig=None, images=None):
        if images is not None:
            substitute(env, 0, self.kit, lambda k, f, side: images[k][:, f])
        if rig is None:
            rig = RandomMount(env)
        return configure(env, rig, self.index, True, seed=self.seed, slots=self.slots)

    def layout(self, env, seed, index, fruit):
        assert (seed, index, fruit) == (self.seed, self.index, None)
        self.setup(env)
        return KEY


def record(i, plan):
    path = FOLDER / f"{i:02}.json"
    row = json.loads(path.read_text())
    assert (
        row["index"] == i
        and row["case"] == plan["cases"][i]
        and row["seed"] == plan["seed"]
    )
    assert row["trace_sha256"] == checksum(path.with_suffix(".npz"))
    return row


def residual(env, task, site):
    xy = np.stack([env.data.body(k).xpos[:2] for k in CUBES])
    delta = (xy - site - np.asarray(CELL_CENTERS)[task.slots]) * 1000
    shift = delta.mean(0)
    return {
        "translation_mm": shift.tolist(),
        "residual_mm": np.linalg.norm(delta - shift, axis=1).tolist(),
    }


def episode(i):
    plan = get_plan()
    path = FOLDER / f"{i:02}.npz"
    if path.with_suffix(".json").exists():
        return record(i, plan)
    task = ShiftedKit(int(plan["seed"]), i, plan["cases"][i])
    print("trial", i, LABELS[task.kit], task.command, flush=True)
    policy = load(WEIGHTS)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        mount = task.setup(env, rig, cards())
        row = run_trial(env, policy, None, path, kit_task=task, ticks=plan["ticks"])
        pos = residual(env, task, row["site"])
        row.update(
            seed=plan["seed"],
            index=i,
            key=KEY,
            case=plan["cases"][i],
            count=4,
            trace_sha256=checksum(path),
            mount=mount,
            relative=pos,
        )
        write(path.with_suffix(".json"), row)
        print(i, task.command, row["steps"], row["placed"], row["success"], flush=True)
    finally:
        env.close()


def verify():
    plan = get_plan()
    seed = int(plan["seed"])
    rows = []
    for i, case in enumerate(plan["cases"]):
        env = Sim(render=False, light_render=True)
        try:
            task = ShiftedKit(seed, i, case)
            row = record(i, plan)
            with np.load(FOLDER / f"{i:02}.npz") as log:
                hit = replay(env, task.layout, seed, None, i, row, log, kit_task=task)
                assert hit == row["success"]
            assert residual(env, task, row["site"]) == row["relative"]
            rows.append(row)
        finally:
            env.close()
    success = sum(r["success"] for r in rows)
    totals = {
        "seed": str(seed),
        "replayed": len(rows),
        "successes": success,
        "passed": success >= plan["required"],
        "stopped": sum(r["stopped"] for r in rows),
        "commands": sum(r["steps"] for r in rows),
        "placed": sum(len(r["placed"]) for r in rows),
        "inventory": sum(
            r["predicted"] == r["available"] and r["number"] == 4 for r in rows
        ),
    }
    write(FOLDER / "results.json", dict(**totals, trials=rows))
    write(FOLDER / "verified.json", totals)
    print(totals, flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--index", type=int, choices=range(5))
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.plan:
        prepare_plan()
    elif args.verify:
        verify()
    else:
        episode(args.index)
