"""Supplemental mixed-kit series. The standard acceptance protocols remain separate."""

import argparse
import json
import secrets
from pathlib import Path

import numpy as np
import torch

from evaluate import checksum, write
from library_scene import COMMANDS, inventory
from library_trial import KitTask
from neural_trial import run_trial
from pixel_layout import NAME, layout
from reference_policy import load
from sim import Sim
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_sources import TrainingSim
from training.unseen_mixed import BASE, CARDS, encode_image, tiles
from training.unseen_mixed_lift import WEIGHTS
from verify_neural import replay

FOLDER = Path("outputs/unseen/u153")


def schedule(seed):
    tasks = []
    for target in range(4):
        rng = np.random.default_rng([seed, target, 1533271])
        faces = rng.choice(6, 3, replace=False)
        counts = rng.permutation([1, 2, 3])
        for j, other in enumerate(k for k in range(4) if k != target):
            tasks.append([target, other, int(faces[j]), int(counts[j])])
    np.random.default_rng([seed, 1533272]).shuffle(tasks)
    return tasks


class MixedTask(KitTask):
    def __init__(self, seed, index, case):
        self.kit, self.other, self.face, count = case
        names = COMMANDS + tuple(
            c for _, p in CARDS for _, c in json.loads(p.read_text())
        )
        self.command = names[6 * self.kit + self.face]
        self.slots = inventory(np.random.default_rng([seed, index, 6513]), 0, count)
        self.ids = self.slots % 4 + 4 * np.where(self.slots < 4, self.kit, self.other)

    def bind(self, env, cards):
        for slot, key in enumerate((self.kit, self.other)):
            substitute(env, slot, key, lambda k, f, side: cards[k][:, f])
        env.bind(self.slots)


def specification(seed):
    prereq = json.loads((BASE / "u146-plan.json").read_text())
    assert checksum(WEIGHTS) == prereq["weights"]
    sources = [
        "data/library/sim/scene.xml",
        "scene/assets/so101/arm.xml",
        "evaluate.py",
        "library_trial.py",
        "library_scene.py",
        "neural_trial.py",
        "reference_policy.py",
        "pixel_layout.py",
        "pixel_render.py",
        "sim.py",
        "task.py",
        "robust_scene.py",
        "training/closed_mount.py",
        "training/unseen_mixed.py",
        "training/unseen_mixed_lift.py",
        "training/unseen_mixed_task.py",
        "training/kit_unseen.py",
        "training/trio_sources.py",
        "verify_neural.py",
        *(str(p) for p in sorted(Path("brain_act").glob("*.py"))),
        *(str(p) for _, p in CARDS),
    ]
    return {
        "seed": str(seed),
        "cases": schedule(seed),
        "ticks": 5000,
        "required": 10,
        "weights": prereq["weights"],
        "textures": prereq["textures"],
        "files": {p: checksum(Path(p)) for p in sources},
    }


def pictures(plan):
    cards = [tiles(k) for k in range(4)]
    assert [encode_image(x) for x in cards] == plan["textures"]
    return cards


def get_plan(create=False):
    planfile = FOLDER / "plan.json"
    if not planfile.exists() and create:
        FOLDER.mkdir(parents=True, exist_ok=True)
        write(planfile, specification(secrets.randbits(128)))
    plan = json.loads(planfile.read_text())
    assert plan == specification(int(plan["seed"]))
    return plan


def load_result(i, case, seed):
    path = FOLDER / f"{i:02}.json"
    record = json.loads(path.read_text())
    assert (record["seed"], record["index"], record["case"]) == (str(seed), i, case)
    assert record["trace_sha256"] == checksum(path.with_suffix(".npz"))
    return record


def execute(plan, seed, i):
    case = plan["cases"][i]
    task = MixedTask(seed, i, case)
    path = FOLDER / f"{i:02}.npz"
    if path.with_suffix(".json").exists():
        return load_result(i, case, seed)
    print("trial", i, task.command, case, flush=True)
    cards = pictures(plan)
    model = load(WEIGHTS)
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        task.bind(env, cards)
        layout(env, seed, i, None)
        spec, shift = rig.vary(seed, i, shifted=True)
        row = run_trial(env, model, None, path, kit_task=task, ticks=plan["ticks"])
        row.update(
            seed=str(seed),
            index=i,
            key=NAME,
            case=case,
            count=case[-1],
            trace_sha256=checksum(path),
            conditions=spec,
            displacement=shift.tolist(),
        )
        write(path.with_suffix(".json"), row)
        print(
            i,
            task.command,
            row["steps"],
            row["available"],
            row["predicted"],
            row["placed"],
            row["success"],
            flush=True,
        )
        return row
    finally:
        env.close()


def check(plan, seed):
    records = []
    env = Sim(render=False, light_render=True)
    try:
        for i, case in enumerate(plan["cases"]):
            task = MixedTask(seed, i, case)
            row = load_result(i, case, seed)
            with np.load(FOLDER / f"{i:02}.npz") as log:
                hit = replay(env, layout, seed, None, i, row, log, kit_task=task)
                assert hit == row["success"]
            records.append(row)
    finally:
        env.close()
    assert len(records) == len({tuple(t["case"][:2]) for t in records}) == 12
    success = sum(r["success"] for r in records)
    totals = {
        "seed": str(seed),
        "replayed": len(records),
        "successes": success,
        "counts": [
            sum(r["success"] for r in records if r["count"] == n) for n in range(1, 4)
        ],
        "inventory": sum(
            r["number"] == r["count"] and r["available"] == r["predicted"]
            for r in records
        ),
        "stopped": sum(r["stopped"] for r in records),
        "untouched": sum(r["others_untouched"] for r in records),
        "available": sum(r["count"] for r in records),
        "placed": sum(len(r["placed"]) for r in records),
        "commands": sum(r["steps"] for r in records),
        "passed": success >= plan["required"],
    }
    write(FOLDER / "results.json", dict(**totals, trials=records))
    write(FOLDER / "verified.json", totals)
    print(totals, flush=True)


@torch.inference_mode()
def run():
    prepare()
    p = argparse.ArgumentParser()
    args = p.add_mutually_exclusive_group(required=True)
    args.add_argument("--plan", action="store_true")
    args.add_argument("--index", type=int, choices=range(12))
    args.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    plan = get_plan(opt.plan)
    seed = int(plan["seed"])
    if opt.plan:
        pictures(plan)
        print("seed", seed, plan["cases"], flush=True)
    elif opt.verify:
        check(plan, seed)
    else:
        execute(plan, seed, opt.index)


if __name__ == "__main__":
    run()
