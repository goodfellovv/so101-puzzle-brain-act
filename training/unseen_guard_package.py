"""U272. Add trained heads to U205 without dependence on registered imagery."""

import argparse
import hashlib

import numpy as np
import torch

from brain_act.corrective_policy import CorrectiveACT, attach
from brain_act.neural import text_input
from evaluate import checksum
from reference_policy import build
from training.kit_data import prepare
from training.unseen_disengagement import net_state
from training.unseen_grip_data import MODELS
from training.unseen_moved_audit import FIRST, TEMP, data
from training.unseen_texture import read

BASE = MODELS / "u205-package.pt"
OUT = MODELS / "u272-package.pt"
SOURCES = {"picture": "u247", "presence": "u264", "readout": "u253"}


def save():
    from training.unseen_corrective_act import WEIGHTS
    from training.unseen_fruit_guard import VISION

    assert not OUT.exists()
    for name, digest in {**WEIGHTS, "u264": VISION}.items():
        assert checksum(MODELS / f"{name}.pt") == digest
    parts = {k: read(MODELS / f"{value}.pt") for k, value in SOURCES.items()}
    package = read(BASE)
    assert "correction" not in package["core"]
    package["core"]["correction"] = parts
    torch.save(package, OUT)
    print("package", checksum(OUT), flush=True)


def same(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
        return 1
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        return sum(same(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)):
        return sum(same(v, w) for v, w in zip(left, right, strict=True))
    assert left == right
    return 0


def check_base():
    package = read(OUT)
    parts = package["core"].pop("correction")
    old = same(read(BASE), package)
    added = sum(same(read(MODELS / f"{v}.pt"), parts[k]) for k, v in SOURCES.items())
    print("verified base tensors", old, "added", added, flush=True)


def episode(net, i):
    row, poses, records, sha, _ = data(i)
    cmd = text_input(row["text"])
    state = net.initial()
    difference = 0.0
    with (TEMP / f"{i:02}.rgb").open("rb") as stream:
        home = None
        for t in range(56):
            top, wrist = [
                torch.frombuffer(
                    bytearray(stream.read(240 * 320 * 3)), dtype=torch.uint8
                ).reshape(240, 320, 3)
                for _ in range(2)
            ]
            if home is None:
                home = wrist.clone()
            for index, img in enumerate((top, wrist)):
                assert (
                    hashlib.sha256(img.numpy().tobytes()).hexdigest() == sha[t, index]
                )
            q = torch.tensor(poses[t, :6], dtype=torch.float32)[None]
            obs = records[t]
            previous = state
            event, goal, raw, state = net(cmd, top, wrist, q, state)
            active = int(state[1][3][0, net.act.base_width])
            assert int(event) == obs[18] and active == obs[19]
            np.testing.assert_array_equal(goal[0].numpy(), obs[20:])
            np.testing.assert_array_equal(raw[0].numpy(), obs[6:12])
            if t == 54:
                _, other, alt, shadow = net(cmd, top, home, q, previous)
                assert torch.equal(goal, other) and active
                difference = float((alt - raw).abs().max())
                print(
                    "trial",
                    i,
                    "difference",
                    difference,
                    "counterfactual gate",
                    int(shadow[1][3][0, net.act.base_width]),
                    flush=True,
                )
    return difference


@torch.inference_mode()
def run():
    from training.unseen_extension import passed

    assert all(passed(k) for k in ("u256", "u264", "u265", "u266", "u267"))
    text = (MODELS.parents[1] / "experiments/unseen/results/u268.log").read_text()
    assert all(f"group {i} passed True" in text for i in range(4))
    if not OUT.exists():
        save()
    check_base()
    deltas = []
    for j in range(4):
        state = net_state(FIRST + j, "u272-package")
        net = build(state)
        if not isinstance(net.act, CorrectiveACT):
            net = attach(net, state["correction"])
        for i in range(3 * j, 3 * j + 3):
            deltas.append(episode(net, i))
        del state, net
    print(
        "pairs",
        len(deltas) * 56,
        "changed >0.1",
        sum(d > 0.1 for d in deltas),
        "passed",
        max(deltas) > 0.1,
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    (save if p.parse_args().rebuild else run)()
