"""Variable-inventory simulation. Ground truth is used only in setup and grading."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from brain_act.kit import load
from library_scene import LibrarySim, configure_foreign, inventory
from neural_trial import run_trial
from pixel_layout import layout
from sim import CELL_CENTERS, CUBES, POSITION_TOLERANCE, YAW_TOLERANCE
from task import face_yaw, on_table, top_face, upright, yaw_error
from training.closed_mount import RandomMount
from training.kit_data import OUT, prepare
from trio_scene import ALL, TrioSim, mix

DOG_PILOTS = [(12, 4), (17, 2), (14, 3), (15, 0)]
PILOTS = [(8, 2), (7, 3), (10, 4), (9, 0)]


class KitTask:
    def __init__(self, label, ids):
        self.command = ALL[label]
        self.kit, self.face = divmod(label, 6)
        self.ids = ids

    def collection_matches(self, sample):
        expected = getattr(self, "expected_collection", self.kit)
        return bool(sample.max() > 0.5 and int(sample.argmax()) == expected)

    stickers = None

    def placement(self, identity):
        kit, block = divmod(int(identity), 4)
        if kit == 2 and kit == self.kit and self.stickers is not None:
            (target,) = (
                (q, f, k)
                for f, (picture, q, k) in enumerate(self.stickers[block])
                if picture == self.face
            )
            return target
        return block, self.face, 0

    def score(self, s, site, poses, samples, decisions):
        wanted = {self.placement(i)[0] for i in self.ids if i // 4 == self.kit}
        cards = []
        foreign = []
        for i, identity in enumerate(self.ids):
            kit = int(identity) // 4
            part, side, turn = self.placement(identity)
            body = s.data.body(CUBES[i])
            addr = int(s.model.joint(CUBES[i] + "_free").qposadr[0])
            trace = poses[:, addr : addr + 3]
            d = np.linalg.norm(body.xpos[:2] - site - CELL_CENTERS[part])
            yaw = yaw_error(face_yaw(body, side), -turn * np.pi / 2)
            success = (
                d <= POSITION_TOLERANCE
                and yaw <= YAW_TOLERANCE
                and upright(body, side)
                and on_table(s, body)
            )
            card = {
                "body": i,
                "identity": int(identity),
                "part": part,
                "wanted": kit == self.kit,
                "face": int(top_face(body)),
                "center_mm": float(d * 1000),
                "yaw_deg": float(np.rad2deg(yaw)),
                "lift_mm": float((trace[:, 2].max() - trace[0, 2]) * 1000),
                "shift_mm": float(np.linalg.norm(trace[-1] - trace[0]) * 1000),
                "success": bool(success and kit == self.kit),
            }
            if self.stickers is not None:
                card.update(target_side=side, print_turn=turn)
            cards.append(card)
            if kit != self.kit:
                foreign.append(card)
        done = {x["part"] for x in cards if x["success"]}
        untouched = all(x["lift_mm"] < 5 and x["shift_mm"] <= 2 for x in foreign)
        arm = s.model.body("base").id
        boxes = {s.model.body(n).id for n in CUBES}
        roots = s.model.body_rootid
        clear = not any(
            (a == arm and b in boxes) or (b == arm and a in boxes)
            for a, b in (roots[s.model.geom_bodyid[c.geom]] for c in s.data.contact)
        )
        tip = s.data.site("gripperframe").xpos
        clear = bool(
            clear and tip[2] >= 0.09 and np.linalg.norm(tip[:2] - site) >= 0.10
        )
        values = samples["inventory"]
        count = int(values[4:].argmax())
        predicted = set(np.flatnonzero(values[:4] > 0.5).tolist())
        honest = (
            count == len(wanted)
            and predicted == wanted
            and self.collection_matches(samples["collection"])
        )
        choices = all(
            t[0] in wanted and t[1] == self.face and t[2] == 0 and t[3] == t[0]
            for _, _, t in decisions
            if t is not None
        )
        return {
            "available": sorted(wanted),
            "predicted": sorted(predicted),
            "number": count,
            "placed": sorted(done),
            "cards": cards,
            "withdrawn": clear,
            "others_untouched": untouched,
            "correct_queries": choices,
            "success": bool(
                honest and done == wanted and clear and untouched and choices
            ),
        }


def arrange(s, seed, index, label, count):
    rng = np.random.default_rng([seed, index, 6513])
    ids = (mix if isinstance(s, TrioSim) else inventory)(rng, label // 6, count)
    s.bind(ids)
    layout(s, seed, index, None)
    rig = RandomMount(s)
    spec, shift = rig.vary(seed, index, shifted=True)
    task = KitTask(label, ids)
    task.stickers = getattr(s, "stickers", None)
    return task, spec, shift.tolist()


@torch.inference_mode()
def episode(
    weights, folder, seed, index, label, count, verbose=True, foreign=False, trio=False
):
    prepare()
    folder.mkdir(exist_ok=True, parents=True)
    policy = load(weights)
    env = TrioSim() if trio else LibrarySim()
    try:
        artwork = configure_foreign(env, seed, index, label) if foreign else None
        task, spec, shift = arrange(env, seed, index, label, count)
        print("trial", seed, index, task.command, flush=True)

        def snapshot(poses, goals, decisions, sites, samples):
            prefix = folder / f"{index:02}.partial"
            partial = {
                "available": [int(k % 4) for k in task.ids if k // 4 == task.kit],
                "predicted": np.flatnonzero(samples["inventory"][:4] > 0.5).tolist(),
                "site": sites[0].tolist(),
                "success": None,
                "command": task.command,
                "cards": [
                    {
                        "identity": int(k),
                        "wanted": bool(k // 4 == task.kit),
                        "part": int(k % 4),
                    }
                    for k in task.ids
                ],
                "decisions": decisions,
            }
            np.savez(str(prefix) + ".npz", qpos=poses, goal=goals, **samples)
            Path(str(prefix) + ".json").write_text(
                json.dumps(partial, ensure_ascii=False)
            )

        row = run_trial(
            env,
            policy,
            None,
            folder / f"{index:02}.npz",
            kit_task=task,
            verbose=verbose,
            snapshot=snapshot if verbose else None,
        )
        row.update(
            seed=seed,
            index=index,
            label=label,
            count=count,
            conditions=spec,
            displacement=shift,
            collections=3 if trio else 2,
        )
        if artwork:
            row["foreign_art"] = artwork
        from evaluate import checksum, write

        row["trace_sha256"] = checksum(folder / f"{index:02}.npz")
        write(folder / f"{index:02}.json", row)
        for suffix in ("json", "npz"):
            (folder / f"{index:02}.partial.{suffix}").unlink(missing_ok=True)
        print(
            "available",
            row["available"],
            "predicted",
            row["predicted"],
            "placed",
            row["placed"],
            "success",
            row["success"],
            flush=True,
        )
        return row
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("--model", default="k07")
    p.add_argument("--trio", action="store_true")
    a = p.parse_args()
    episode(
        OUT / (a.model + ".pt"),
        Path("outputs/library") / a.model,
        841610 if a.trio else 493816,
        a.index,
        *(DOG_PILOTS if a.trio else PILOTS)[a.index],
        trio=a.trio,
    )
