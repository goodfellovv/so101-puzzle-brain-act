"""U344 and U345. Test the same catalogue on independent print schemes and overlaps."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from sticker_registration import standard
from training.unseen_multi_layout import KITCHEN, OUT, ROOT, TABLE
from training.unseen_shared_scene import INDEX, SEED, SETS, schedule
from training.unseen_stickers import commands, observation, plates, score

MODEL = "0db82cca61769b849989fe76fdc3669fc82a22c0c050500dddbb441e471357cc"
PAIRED = Path("outputs/unseen/u344")
SHARED = Path("outputs/unseen/u345")


def paired():
    import torch

    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    assert checksum(OUT) == MODEL
    PAIRED.mkdir(exist_ok=True, parents=True)
    old = json.loads((ROOT / "u335/results.json").read_text())["trials"]
    rows = []
    with torch.inference_mode():
        net = load(OUT)
        prompts = list(commands())
        for idx, r in enumerate(old):
            scene, pic = divmod(idx, 6)
            assert [r["scene"], r["picture"]] == [scene, pic]
            if pic == 0:
                case = observation(scene + 6)
            u = score(net, case, prompts[pic], r["expected"], pic, slot=7)
            rows.append(
                {"scene": scene, "picture": pic, "expected": r["expected"], "answer": u}
            )
            if len(rows) % 30 == 0:
                print("answers", len(rows), flush=True)
    stats = {
        "correct": sum(t["answer"]["correct"] for t in rows),
        "action": sum(t["answer"]["action"] for t in rows),
        "empty": sum(
            t["answer"]["event"] == "stop" and not t["expected"] for t in rows
        ),
        "total": len(rows),
    }
    stats["passed"] = (
        stats["correct"] >= 111 and stats["empty"] == 24 and len(rows) == 120
    )
    write(PAIRED / "results.json", {"summary": stats, "weights": MODEL, "trials": rows})
    print(stats, flush=True)


def grip():
    from training.unseen_sticker_grip import check

    assert checksum(OUT) == MODEL
    PAIRED.mkdir(exist_ok=True, parents=True)
    check(checkpoint=OUT, slot=7, destination=PAIRED / "held.json", compare=False)


def scheme(name):
    if name == "islands":
        return json.loads(TABLE.read_text())
    if name == "kitchen":
        return json.loads(KITCHEN.read_text())
    return standard()


def cases():
    for name, bodies, target in schedule():
        if target:
            kit, face, blocks = target
            labels = scheme(SETS[INDEX.index(kit)])
            parts = sorted(q for i in blocks for p, q, _ in labels[i] if p == face)
            target = [kit, face, parts]
        yield name, bodies, target


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def render():
    from training.closed_mount import RandomMount
    from training.unseen_mixed_six import sensors
    from training.unseen_motion_clips import make, paint

    assert checksum(OUT) == MODEL
    SHARED.mkdir(exist_ok=True, parents=True)
    slots = []
    for name in SETS:
        files = Path(f"data/unseen/{name}.zip"), ROOT / f"cards/{name}.json"
        slots.append(plates(files, scheme(name)))
    deck = np.concatenate(slots)
    entries = list(cases())
    assert len(entries) == 96 and sum(t[-1] is None for t in entries) == 32
    plan = {"seed": SEED, "cases": entries, "weights": MODEL, "plates": digest(deck)}
    write(SHARED / "plan.json", plan)
    env = make(deck[entries[0][1]])
    hashes = []
    try:
        rig = RandomMount(env)
        for i, (_, bodies, _) in enumerate(entries):
            if i:
                paint(env, deck[bodies])
            data = sensors(env, rig, SEED, i)
            np.savez(SHARED / f"{i:02}.npz", **data)
            hashes.append([digest(x) for x in data.values()])
    finally:
        env.close()
    assert len({h[0] for h in hashes}) == 96
    write(SHARED / "hashes.json", hashes)
    print("verified scenes", len(hashes), flush=True)


def shared():
    import torch

    from brain_act.neural import text_input
    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    assert checksum(OUT) == MODEL
    plan = json.loads((SHARED / "plan.json").read_text())
    assert plan["cases"] == json.loads(json.dumps(list(cases())))
    hashes = json.loads((SHARED / "hashes.json").read_text())
    rows = []
    with torch.inference_mode():
        net = load(OUT)
        for i, (command, _, target) in enumerate(cases()):
            with np.load(SHARED / f"{i:02}.npz") as z:
                inputs = [z[key] for key in ("top", "wrist", "q")]
            assert [digest(x) for x in inputs] == hashes[i]
            top, wrist, q = map(torch.from_numpy, inputs)
            kit, face, truth = target or (None, None, [])
            row = score(
                net,
                (top, wrist, q[None].float()),
                text_input(command),
                truth,
                face,
                slot=kit,
            )
            row["action"] = row["action"] and row["kit"] == ([kit] if target else [])
            if target is None:
                row["correct"] = (
                    row["action"] and not row["parts"] and row["count"] == 0
                )
            rows.append(
                {"index": i, "target": target, "command": command, "answer": row}
            )
            if (i + 1) % 24 == 0:
                print("decisions", i + 1, flush=True)
    stats = {
        "correct": sum(r["answer"]["correct"] for r in rows if r["target"]),
        "first": sum(r["answer"]["action"] for r in rows if r["target"]),
        "stop": sum(r["answer"]["action"] for r in rows if not r["target"]),
        "total": len(rows),
    }
    stats["passed"] = (
        stats["first"] >= 60 and stats["correct"] >= 58 and stats["stop"] >= 30
    )
    write(SHARED / "results.json", {"summary": stats, "weights": MODEL, "trials": rows})
    print(stats, flush=True)


if __name__ == "__main__":
    jobs = {"paired": paired, "grip": grip, "render": render, "shared": shared}
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=list(jobs))
    jobs[p.parse_args().job]()
