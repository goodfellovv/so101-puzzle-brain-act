"""Recompute the first full control tick from each recorded pair of camera frames."""

import argparse
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from brain_act.neural import text_input
from evaluate import checksum
from reference_policy import load


@torch.inference_mode()
def run(archive, weights, series):
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    actuators = ET.parse("scene/assets/so101/arm.xml").findall("actuator/position")
    limits = np.stack([np.fromstring(a.get("ctrlrange"), sep=" ") for a in actuators]).T
    assert limits.shape == (2, 6)
    with ZipFile(archive) as source:
        plan = json.loads(source.read(f"{series}/plan.json"))
        results = json.loads(source.read(f"{series}/results.json"))
        assert checksum(weights) == plan["frozen"][str(weights)]
        for name, value in (("results", results), ("plan", plan)):
            assert (
                json.loads(Path(f"experiments/unseen/{series}/{name}.json").read_text())
                == value
            )
        assert len(results["trials"]) == 10
        model = load(weights)
        count = 0
        for i, row in enumerate(results["trials"]):
            payload = source.read(f"{series}/{i:02}.npz")
            assert hashlib.sha256(payload).hexdigest() == row["trace_sha256"]
            with np.load(io.BytesIO(payload)) as trace:
                rgb = [trace[key] for key in ("top0", "wrist0")]
                assert [hashlib.sha256(x.tobytes()).hexdigest() for x in rgb] == trace[
                    "sha256"
                ][0].tolist()
                q = torch.tensor(trace["qpos"][0, :6], dtype=torch.float32)[None]
                command = text_input(row["command"])
                event, goal, raw, hidden = model(
                    command, *map(torch.from_numpy, rgb), q, model.initial()
                )
                assert int(event) == int(trace["event"][0])
                np.testing.assert_array_equal(raw[0].numpy(), trace["raw"][0])
                np.testing.assert_array_equal(goal[0, 22:24].numpy(), trace["site"][0])
                np.testing.assert_array_equal(goal[0, 24:].numpy(), trace["collection"])
                np.testing.assert_array_equal(
                    hidden[0][5][0, 6:].numpy(), trace["inventory"]
                )
                if row["steps"]:
                    fields = [
                        int(t.argmax()) for t in goal[:, :22].split([4, 6, 4, 8], 1)
                    ]
                    np.testing.assert_array_equal(fields, trace["goal"][0])
                    sent = np.clip(raw[0].double().numpy(), *limits)
                    np.testing.assert_array_equal(sent, trace["action"][0])
                    count += 1
                print(i, row["command"], "matched", flush=True)
        print(
            series,
            "first observations",
            i + 1,
            "sent",
            count,
            "seed",
            plan["seed"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("series")
    opts = p.parse_args()
    run(opts.archive, opts.weights, opts.series)
