"""U319. Same command, different pictures. No control steps beyond the initial one."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import checksum, write

ROOT = Path("outputs/unseen/u319")
PLATES = ROOT / "plates.npy"
CHECKPOINT = Path("checkpoints/unseen/u318.pt")
SEED = 90148921
SETS = ["ocean", "islands", "transport", "kitchen"]
INDEX = [6, 13, 12, 7]
NAMES = [("Собери краба.", [(0, 5), (1, 2)]), ("Собери парусник.", [(1, 1), (2, 4)])]


def schedule():
    for k, (name, choices) in enumerate(NAMES):
        for j in range(48):
            rng = np.random.default_rng([SEED, k, j, 319])
            expected = None
            if j < 32:
                source, face = choices[j % 2]
                n = (j // 2) % 4 + 1
                parts = rng.permutation(4)[:n]
                expected = [INDEX[source], face, sorted(parts.tolist())]
                slots = list(source * 4 + parts)
            elif j < 40:
                n = 1 + (j % 3)
                slots = []
                for (src, _), m in zip(choices, (n, 4 - n), strict=True):
                    slots.extend(4 * src + rng.permutation(4)[:m])
            else:
                slots = []
            slots.extend(12 + rng.permutation(4)[: 4 - len(slots)])
            yield name, rng.permutation(slots).tolist(), expected


def plan():
    from training.kit_data import prepare
    from training.unseen_linked_catalogue import kit
    from training.unseen_mixed import tiles
    from training.unseen_texture import read

    prepare()
    ROOT.mkdir(exist_ok=True, parents=True)
    state = read(CHECKPOINT)
    cards = [kit(slug) for slug in SETS]
    assert len(state["sources"]) == 12
    for (archive, manifest), index in zip(cards, INDEX, strict=True):
        assert state["sources"][index - 2] == {
            "archive": checksum(archive),
            "card": checksum(manifest),
        }
    for command, choices in NAMES:
        for index, face in choices:
            assert json.loads(cards[index][1].read_text())[face][1] == command
    images = np.stack([tiles(k + 2, cards) for k in range(len(SETS))])
    np.save(PLATES, images)
    entries = list(schedule())
    assert len(entries) == 96 and sum(r[2] is None for r in entries) == 32
    out = ROOT / "plan.json"
    d = {
        "seed": SEED,
        "weights": checksum(CHECKPOINT),
        "plates": checksum(PLATES),
        "cases": entries,
    }
    if out.exists():
        assert json.loads(out.read_text()) == json.loads(json.dumps(d))
    else:
        write(out, d)
    print("sealed", checksum(out), flush=True)


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def protocol():
    d = json.loads((ROOT / "plan.json").read_text())
    assert checksum(CHECKPOINT) == d["weights"]
    assert d["cases"] == json.loads(json.dumps(list(schedule()))) and d["seed"] == SEED
    return d


def render():
    from training.closed_mount import RandomMount
    from training.unseen_mixed_six import sensors
    from training.unseen_motion_clips import make, paint

    d = protocol()
    assert checksum(PLATES) == d["plates"]
    images = np.load(PLATES).reshape(16, 6, 128, 128, 3)
    env = make(images[d["cases"][0][1]])
    hashes = []
    try:
        rig = RandomMount(env)
        for i, (_, slots, _) in enumerate(d["cases"]):
            if i:
                paint(env, images[slots])
            state = sensors(env, rig, SEED, i)
            np.savez(ROOT / f"{i:02}.npz", **state)
            hashes.append([digest(x) for x in state.values()])
            if (i + 1) % 16 == 0:
                print("rendered", i + 1, flush=True)
    finally:
        env.close()
    assert len({h[0] for h in hashes}) == 96
    write(ROOT / "hashes.json", hashes)


def infer():
    import torch

    from brain_act.neural import EVENTS, text_input
    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    d = protocol()
    hashes = json.loads((ROOT / "hashes.json").read_text())
    net = load(CHECKPOINT)
    rows = []
    with torch.inference_mode():
        for i, (command, _, expected) in enumerate(d["cases"]):
            with np.load(ROOT / f"{i:02}.npz") as z:
                inputs = [z[key] for key in ("top", "wrist", "q")]
            assert [digest(x) for x in inputs] == hashes[i]
            top, wrist, q = map(torch.from_numpy, inputs)
            event, goal, raw, memory = net(
                text_input(command), top, wrist, q[None].float(), net.initial()
            )
            assert raw.shape == (1, 6) and raw.isfinite().all()
            stopped = EVENTS[int(event)] == "stop"
            fields = [int(x.argmax()) for x in goal[:, :22].split([4, 6, 4, 8], 1)]
            address = torch.where(goal[0, 24:] > 0.5)[0].tolist()
            prob = memory[0][5][0, 6:]
            seen = torch.where(prob[:4] > 0.5)[0].tolist()
            number = int(prob[4:].argmax())
            if expected is None:
                exact = stopped and not address and not seen and not number
                correct = stopped and not address
            else:
                kit, face, truth = expected
                correct = (
                    not stopped
                    and address == [kit]
                    and fields[0] in truth
                    and fields[1:] == [face, 0, fields[0]]
                )
                exact = correct and seen == truth and number == len(truth)
            row = {
                "index": i,
                "command": command,
                "expected": expected,
                "hashes": hashes[i],
                "event": EVENTS[int(event)],
                "collection": address,
                "goal": fields if not stopped else None,
                "count": number,
                "parts": seen,
                "output_rad": raw[0].tolist(),
                "correct": correct,
                "exact": exact,
            }
            if not exact:
                print(
                    "mismatch", i, expected, address, fields, number, seen, flush=True
                )
            rows.append(row)
    summary = {}
    for name, present in [("selected", True), ("abstained", False)]:
        group = [r for r in rows if (r["expected"] is not None) == present]
        summary[name] = sum(r["correct"] for r in group)
        summary[name + "_inventory"] = sum(r["exact"] for r in group)
    summary["passed"] = summary["selected"] >= 60 and summary["abstained"] == 32
    write(
        ROOT / "results.json",
        {"summary": summary, "seed": SEED, "model": d["weights"], "rows": rows},
    )
    print("first only", summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["plan", "render", "infer"])
    args = p.parse_args()
    {"plan": plan, "render": render, "infer": infer}[args.job]()
