"""U298. Test one command, one observation and two different reference memories."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from unseen_catalogue import compile_cards, extend

ROOT = Path("checkpoints/unseen")
PACKAGE = ROOT / "u297-package.pt"
EXISTING = ROOT / "u296.pt"
SOURCE = "999679948ee3660f840a0b322c3006cc02e6f667d466360414ca72ea473bc843"
KIT = (Path("data/unseen/ocean.zip"), Path("experiments/unseen/cards/ocean.json"))
ENLARGED = ROOT / "u298.pt"


def read(path):
    return torch.load(path, weights_only=True, mmap=True)


def check_one(net, z, row):
    images = [z[k] for k in ("top0", "wrist0")]
    assert [hashlib.sha256(v.tobytes()).hexdigest() for v in images] == z["sha256"][
        0
    ].tolist()
    q = torch.tensor(z["qpos"][0, :6], dtype=torch.float32)[None]
    event, goal, raw, memory = net(
        text_input(row["command"]), *map(torch.from_numpy, images), q, net.initial()
    )
    assert raw.shape == (1, 6) and raw.isfinite().all()
    evidence = memory[0][5][0, 6:]
    count = int(evidence[4:].argmax())
    parts = torch.where(evidence[:4] > 0.5)[0].tolist()
    fields = [int(x.argmax()) for x in goal[0, :22].split([4, 6, 4, 8])]
    stop = EVENTS[int(event)] == "stop"
    empty = stop and not count and not parts and float(goal[0, 24:].sum()) == 0
    known = (
        not stop
        and count == 4
        and parts == list(range(4))
        and int(goal[0, 24:].argmax()) == 6
        and fields[1:] == [row["label"] % 6, 0, fields[0]]
    )
    print(
        row["command"],
        EVENTS[int(event)],
        "count",
        count,
        "available",
        parts,
        "goal",
        fields if not stop else None,
        flush=True,
    )
    return empty, known


@torch.inference_mode()
def run(archive):
    prepare()
    assert checksum(EXISTING) == SOURCE
    extended = extend(read(EXISTING), compile_cards(read(PACKAGE), [KIT]))
    if not ENLARGED.exists():
        torch.save(extended, ENLARGED)
    cached = read(ENLARGED)
    assert cached.pop("sources") == extended.pop("sources")
    torch.testing.assert_close(cached, extended, atol=0, rtol=0)
    del cached, extended
    print("package", checksum(PACKAGE), "updated", checksum(ENLARGED), flush=True)
    totals = []
    with ZipFile(archive) as source:
        original = json.loads(Path("experiments/unseen/u61/results.json").read_text())
        assert original == json.loads(source.read("u61/results.json"))
        trials = original["trials"]
        assert len(trials) == 10 and len({t["command"] for t in trials}) == 6
        for n, path in enumerate([EXISTING, ENLARGED]):
            net = load(path)
            count = 0
            for i, row in enumerate(trials):
                assert row["sources"] == {
                    "archive": checksum(KIT[0]),
                    "card": checksum(KIT[1]),
                }
                payload = source.read(f"u61/{i:02}.npz")
                assert hashlib.sha256(payload).hexdigest() == row["trace_sha256"]
                with np.load(io.BytesIO(payload)) as z:
                    count += int(check_one(net, z, row)[n])
            totals.append(count)
            del net
    passed = totals[0] == 10 and totals[1] >= 9
    print(
        "stopped",
        totals[0],
        "recognized",
        totals[1],
        "passed",
        passed,
        flush=True,
    )
    if not passed:
        raise RuntimeError("Paired first-action test failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    run(parser.parse_args().archive)
