"""U334/335. Repeated commands on one image, physical labels only for grading."""

import argparse
import hashlib
import io
import json
import secrets
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluate import checksum, write
from sticker_registration import standard, validate

BASE = Path("outputs/unseen/u334")
KIT = Path("data/unseen/kitchen.zip"), Path("experiments/unseen/cards/kitchen.json")
CONTROL = Path("data/unseen/music.zip"), Path("experiments/unseen/cards/music.json")
SOURCE = Path("checkpoints/unseen/u297-package.pt")
OUT = Path("checkpoints/unseen/u334.pt")
DIGEST = "197524f1470eca1ccdb793662d7f9837fa94cf8f616bdf29b4d6f94180fa68e3"
PLAN = BASE / "plan.json"


def generated(seed):
    rng = np.random.default_rng([seed, 334])
    order = np.stack([rng.permutation(4) for _ in range(6)])
    physical = [
        [[int(p), int(order[p, b]), int(rng.integers(4))] for p in rng.permutation(6)]
        for b in range(4)
    ]
    validate(physical)
    cases = []
    for i in range(20):
        n = i % 5
        ids = [*rng.permutation(4)[:n], *(4 + rng.permutation(4)[: 4 - n])]
        cases.append(rng.permutation(ids).tolist())
    return {
        "seed": seed,
        "layout": physical,
        "cases": cases,
        "package": DIGEST,
        "kit": [checksum(p) for p in (*KIT, *CONTROL)],
    }


def plan():
    BASE.mkdir(parents=True, exist_ok=True)
    if not PLAN.exists():
        write(PLAN, generated(secrets.randbits(128)))
    data = protocol()
    write(BASE / "layout.json", data["layout"])
    print("seed", data["seed"], "plan", checksum(PLAN), flush=True)


def protocol():
    p = json.loads(PLAN.read_text())
    assert p == generated(p["seed"])
    return p


def plates(card, layout):
    """Put the actual stickers on the physical plates. No enrollment mapping."""
    images = []
    archive, manifest = card
    names = json.loads(manifest.read_text())
    with ZipFile(archive) as z:
        for block in layout:
            for picture, quad, k in block:
                with Image.open(
                    io.BytesIO(z.read(f"{names[picture][0]}{quad + 1}.jpg"))
                ) as im:
                    rgb = im.convert("RGB").resize((128, 128))
                    # The simulator stores texture rows bottom to top.
                    images.append(np.rot90(np.asarray(rgb), k)[::-1])
    return np.stack(images).reshape(4, 6, 128, 128, 3)


def render():
    from training.closed_mount import RandomMount
    from training.unseen_mixed_six import sensors
    from training.unseen_motion_clips import make, paint

    p = protocol()
    deck = np.concatenate([plates(KIT, p["layout"]), plates(CONTROL, standard())])
    env = make(plates(KIT, standard()))
    records = []
    try:
        rig = RandomMount(env)
        for i in range(26):
            if i >= 6:
                paint(env, deck[p["cases"][i - 6]])
            rgb = sensors(env, rig, p["seed"], i)
            np.savez(BASE / f"{i:02}.npz", **rgb)
            records.append(
                [hashlib.sha256(v.tobytes()).hexdigest() for v in rgb.values()]
            )
    finally:
        env.close()
    assert len({r[0] for r in records}) == 26
    write(BASE / "hashes.json", records)
    print("rendered", len(records), "views", 52, flush=True)


def observation(i):
    import torch

    with np.load(BASE / f"{i:02}.npz") as z:
        arrays = [z[name] for name in ("top", "wrist", "q")]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in arrays] == json.loads(
        (BASE / "hashes.json").read_text()
    )[i]
    top, hand, q = map(torch.from_numpy, arrays)
    return top, hand, q[None].float()


def commands():
    from brain_act.neural import text_input

    for _, text in json.loads(KIT[1].read_text()):
        yield text_input(text)


def network(state, custom):
    from reference_policy import build

    return build({k: v for k, v in state.items() if custom or k != "sticker_keys"})


def compare():
    import torch

    from sticker_registration import compile_layout
    from training.kit_data import prepare
    from training.unseen_guard_package import same

    prepare()
    p = protocol()
    assert checksum(SOURCE) == p["package"]
    package = torch.load(SOURCE, weights_only=True, mmap=True)
    with torch.inference_mode():
        baseline = compile_layout(package, *KIT, standard())
        from reference_setup import card
        from training.trio_projection import encode, rows
        from training.unseen_side import bank

        original, _ = card(KIT[0], json.loads(KIT[1].read_text()))
        packed = torch.stack([x.rot90(0, (-2, -1)) for x in original])
        restored = packed.contiguous(memory_format=torch.channels_last)
        print(
            "strides", original.stride(), packed.stride(), restored.stride(), flush=True
        )
        assert torch.equal(original, packed) and torch.equal(original, restored)
        assert restored.stride() == original.stride()
        a, b, _ = package["projections"]
        x = rows(packed)
        old = {
            "top": encode(torch.nn.functional.linear(x, a)),
            "hand": encode(torch.nn.functional.linear(x, b)),
            "grip": bank(package["side"], packed),
        }
        for name, val in baseline["sticker_keys"].items():
            reference = baseline[name][-24:] if name != "grip" else baseline[name][-1]
            print(
                name,
                "max before",
                float((old[name] - reference).abs().max()),
                "after",
                float((val - reference).abs().max()),
                flush=True,
            )
            assert torch.equal(val, reference.expand_as(val))

        def trace(net):
            for i, cmd in enumerate(commands()):
                camera = observation(i)
                history = net.initial()
                for _ in range(56):
                    decision, goal, u, history = net(cmd, *camera, history)
                    yield decision, goal, u

        originals = list(trace(network(baseline, False)))
        for i, (before, after) in enumerate(
            zip(originals, trace(network(baseline, True)), strict=True)
        ):
            assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True)), i
        assert i == 335
        print("same standard outputs", i + 1, flush=True)
        del originals, baseline
        variant = compile_layout(package, *KIT, p["layout"])
        net = network(variant, True)
        for name, actual in zip(
            ("top", "hand", "grip"),
            (net.brain.sticker_top, net.act.hand, net.act.grip),
            strict=True,
        ):
            keys = variant["sticker_keys"][name]
            assert torch.equal(
                keys, actual[:, -24:] if name != "grip" else actual[:, -1]
            )
            assert len({x.numpy().tobytes() for x in keys}) == 6
        if not OUT.exists():
            torch.save(variant, OUT)
        restored = torch.load(OUT, weights_only=True, mmap=True)
        print("verified tensors", same(restored, variant), flush=True)
        print("stored", checksum(OUT), "passed True", flush=True)


def score(net, case, cmd, truth, face, *, slot=2):
    import torch

    from brain_act.neural import EVENTS

    event, goal, u, h = net(cmd, *case, net.initial())
    assert u.shape == (1, 6) and u.isfinite().all()
    fields = [int(x.argmax()) for x in goal[:, :22].split([4, 6, 4, 8], 1)]
    kit = torch.where(goal[0, 24:] > 0.5)[0].tolist()
    prob = h[0][5][0, 6:]
    count = int(prob[4:].argmax())
    parts = torch.where(prob[:4] > 0.5)[0].tolist()
    stop = EVENTS[int(event)] == "stop"
    correct = parts == truth and count == len(truth) and kit == [slot]
    action = (
        (not stop and fields[0] in truth and fields[1:] == [face, 0, fields[0]])
        if truth
        else stop
    )
    return {
        "correct": correct and action,
        "action": action,
        "parts": parts,
        "count": count,
        "event": EVENTS[int(event)],
        "goal": None if stop else fields,
        "kit": kit,
        "raw": u[0].tolist(),
    }


def evaluate():
    import torch

    from training.kit_data import prepare

    prepare()
    p = protocol()
    rows = []
    with torch.inference_mode():
        for i, slots in enumerate(p["cases"]):
            for picture in range(6):
                truth = sorted(
                    q
                    for k in slots
                    if k < 4
                    for name, q, _ in p["layout"][k]
                    if name == picture
                )
                rows.append({"scene": i, "picture": picture, "expected": truth})
        for key in ["control", "registered"]:
            net = network(
                torch.load(OUT, weights_only=True, mmap=True), key == "registered"
            )
            for idx, row in enumerate(rows):
                if idx % 6 == 0:
                    case = observation(row["scene"] + 6)
                    prompts = list(commands())
                pic = row["picture"]
                row[key] = score(net, case, prompts[pic], row["expected"], pic)
            del net
    stats = {
        key: sum(r[key]["correct"] for r in rows) for key in ["control", "registered"]
    }
    stats.update(
        empty=sum(
            not r["expected"] and r["registered"]["event"] == "stop" for r in rows
        ),
        total=len(rows),
        actions=sum(r["registered"]["action"] for r in rows),
    )
    stats["passed"] = (
        stats["registered"] >= 108
        and stats["empty"] == 24
        and stats["registered"] - stats["control"] >= 30
    )
    write(
        BASE / "results.json",
        {
            "summary": stats,
            "plan": checksum(PLAN),
            "weights": checksum(OUT),
            "trials": rows,
        },
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    jobs = {"plan": plan, "render": render, "identity": compare, "infer": evaluate}
    p.add_argument("job", choices=list(jobs))
    jobs[p.parse_args().job]()
