"""Generate sealed registration datasets and evaluate blind recognition per sticker."""

import argparse
import json
import secrets
from pathlib import Path

import numpy as np

from evaluate import checksum, write
from scan_box import SHOTS, photos
from training.unseen_stickers import DIGEST, SOURCE, generated, plates

ROOT = Path("experiments/unseen")
DEST = Path("outputs/unseen")
NAMES = ["birds", "forest", "garden", "music", "ocean", "toys", "transport", "zoo"]


def kit(name):
    return Path(f"data/unseen/{name}.zip"), ROOT / "cards" / (name + ".json")


def cases(kind, seed):
    if kind == "u347":
        for name, file in [
            ("kitchen", "u334/layout.json"),
            ("islands", "u343/islands.json"),
        ]:
            yield name, json.loads((ROOT / file).read_text())
    elif kind == "u348":
        seq = np.random.default_rng([seed, 348])
        for name in NAMES * 2:
            yield name, generated(int(seq.integers(2**62)))["layout"]
    else:
        raise ValueError(kind)


def protocol(kind):
    dest = DEST / kind
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "plan.json"
    seed = (
        json.loads(file.read_text())["seed"] if file.exists() else secrets.randbits(128)
    )
    schedule = [
        {"name": name, "layout": truth, "source": [checksum(f) for f in kit(name)]}
        for name, truth in cases(kind, seed)
    ]
    plan = {"seed": seed, "package": checksum(SOURCE), "cases": schedule}
    assert plan["package"] == DIGEST
    if not file.exists():
        write(file, plan)
    assert plan == json.loads(file.read_text())
    return plan


def seal(kind):
    data = protocol(kind)
    print("first plan", data["seed"], len(data["cases"]), "boxes", flush=True)


def render(kind):
    from training.unseen_scan_rig import capture

    plan = protocol(kind)
    dest = DEST / kind
    records = []
    for i, row in enumerate(plan["cases"]):
        folder = dest / f"{i:02}"
        deck = plates(kit(row["name"]), row["layout"])
        records.append(capture(folder, deck, plan["seed"], i))
        for shot in records[-1]:
            shot["sha256"] = checksum(folder / (shot["name"] + ".jpg"))
        print("rendered", i, row["name"], flush=True)
    write(dest / "photos.json", records)


def check(kind):
    import torch

    from scan_box import recognize

    torch.set_num_threads(1)
    plan = protocol(kind)
    dest = DEST / kind
    rows = json.loads((dest / "photos.json").read_text())
    inputs = []
    for i, shots in enumerate(rows):
        folder = dest / f"{i:02}"
        for shot, name in zip(shots, SHOTS, strict=True):
            assert name == shot["name"] and shot["sha256"] == checksum(
                folder / (name + ".jpg")
            )
        inputs.append(photos(folder))
    assert len(inputs) == len(plan["cases"])
    package = torch.load(SOURCE, weights_only=True, mmap=True)
    output = []
    stats = {
        "correct": 0,
        "total": len(inputs) * 24,
        "complete": 0,
        "false_accept": 0,
        "rejected": 0,
        "boxes": len(inputs),
    }
    for i, (row, x) in enumerate(zip(plan["cases"], inputs, strict=True)):
        source = kit(row["name"])
        answer = recognize(package, *source, x)
        # Evaluation only. The reader has no access to the simulated arrangement.
        correct = int(
            np.all(
                np.array(answer["candidate"]) == np.array(row["layout"]), axis=-1
            ).sum()
        )
        stats["correct"] += correct
        if answer["accepted"]:
            stats["complete" if correct == 24 else "false_accept"] += 1
            write(dest / f"{i:02}" / "predicted.json", answer["candidate"])
        repeated = x.copy()
        repeated[:, 1] = x[:, 0]
        other = x.copy()
        if kind == "u347":
            other[0, 0].fill(255)
        else:
            other[0, 0] = inputs[(i + 1) % len(inputs)][0, 0]
        controls = [recognize(package, *source, v) for v in (repeated, other)]
        stats["rejected"] += sum(not v["accepted"] for v in controls)
        output.append(
            {
                "index": i,
                "name": row["name"],
                "normal": answer,
                "correct": correct,
                "negative": controls,
            }
        )
        print(
            i,
            row["name"],
            correct,
            answer["accepted"],
            answer["issues"],
            [v["accepted"] for v in controls],
            flush=True,
        )
    stats["passed"] = (
        stats["complete"] >= (2 if kind == "u347" else 15)
        and stats["rejected"] == 2 * len(inputs)
        and stats["false_accept"] == 0
    )
    write(dest / "results.json", {"summary": stats, "trials": output})
    print(stats, flush=True)


if __name__ == "__main__":
    jobs = {"seal": seal, "render": render, "check": check}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["u347", "u348"])
    p.add_argument("job", choices=list(jobs))
    args = p.parse_args()
    jobs[args.job](args.kind)
