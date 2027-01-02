"""U301. Compare original, paraphrased and absent requests on seven known kits."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_byte_attention import FRESH
from training.unseen_unknown import MISSING
from training.unseen_widen import ENLARGED

ROOT = Path("experiments/unseen")
DIGEST = "80857236d24193aed96929c1e6221297ebb0b4599950244d71ba56a988a5b080"
SETS = {153: None, 194: 4, 195: 4, 223: 5, 224: 5, 61: 6, 62: 6}


def variants(command, i, absent):
    noun = command.removeprefix("Собери ").removesuffix(".")
    return [command, FRESH[i % 12].format(noun), absent[i % len(absent)]]


def observation(source, row):
    assert checksum(source) == row["trace_sha256"]
    with np.load(source) as f:
        frames = [f[k] for k in ("top0", "wrist0")]
        assert [hashlib.sha256(x.tobytes()).hexdigest() for x in frames] == f["sha256"][
            0
        ].tolist()
        q = torch.tensor(f["qpos"][0, :6], dtype=torch.float32)[None]
    return [*map(torch.from_numpy, frames), q]


def test(net, cmd, inputs, slot, face, expected):
    event, goal, raw, state = net(text_input(cmd), *inputs, net.initial())
    assert raw.shape == (1, 6) and raw.isfinite().all() and goal.shape == (1, 31)
    inventory = state[0][5][0, 6:]
    count = int(inventory[4:].argmax())
    parts = torch.where(inventory[:4] > 0.5)[0].tolist()
    fields = [int(f.argmax()) for f in goal[0, :22].split([4, 6, 4, 8])]
    selected = torch.where(goal[0, 24:] > 0.5)[0].tolist()
    ok = (
        selected == slot
        and len(expected) == count
        and parts == expected
        and (
            EVENTS[int(event)] == "stop"
            if not expected
            else EVENTS[int(event)] == "start"
            and fields[0] in expected
            and fields[1:] == [face, 0, fields[0]]
        )
    )
    if not ok:
        print(
            "miss",
            cmd,
            "wanted",
            slot,
            face,
            expected,
            "received",
            selected,
            EVENTS[int(event)],
            fields,
            parts,
            count,
            flush=True,
        )
    return int(ok)


@torch.inference_mode()
def run():
    prepare()
    assert checksum(ENLARGED) == DIGEST
    net = load(ENLARGED)
    absent = [
        name
        for kit in MISSING
        if kit != "ocean"
        for _, name in json.loads((ROOT / "cards" / (kit + ".json")).read_text())
    ]
    assert len(absent) == 30
    totals = np.zeros(3, dtype=int)
    n = 0
    for series, k in SETS.items():
        key = f"u{series}"
        rows = json.loads((ROOT / key / "results.json").read_text())["trials"]
        f = Path("outputs/unseen") / key
        if k is not None:
            (f,) = f.glob("acceptance-*")
        correct = np.zeros(3, dtype=int)
        for i, row in enumerate(rows):
            inputs = observation(f / f"{i:02}.npz", row)
            slot, face = (
                (k, row["label"] % 6)
                if k is not None
                else (row["case"][0], row["case"][2])
            )
            for v, cmd in enumerate(variants(row["command"], n, absent)):
                correct[v] += test(
                    net,
                    cmd,
                    inputs,
                    [slot] if v < 2 else [],
                    face,
                    row["available"] if v < 2 else [],
                )
            n += 1
        print(key, len(rows), correct.tolist(), flush=True)
        totals += correct
    passed = n == 72 and bool(np.all(totals >= [68, 68, 72]))
    print(
        "trials",
        n,
        "original, alternate, absent",
        totals.tolist(),
        "passed",
        passed,
        flush=True,
    )


if __name__ == "__main__":
    run()
