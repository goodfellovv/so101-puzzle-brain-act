"""U324. Equip the general catalogue with a learned recurrent goal timing model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_dual_history import make_history
from training.unseen_grip_data import MODELS
from training.unseen_guard_package import same
from training.unseen_linked_catalogue import OUT as ORIGIN
from training.unseen_mounted_clips import cases
from training.unseen_moved_audit import TEMP
from training.unseen_shared_scene import ROOT, digest, protocol
from training.unseen_temporal_return import tokens, written
from training.unseen_texture import read
from training.unseen_widen import PACKAGE
from unseen_catalogue import _fixed

OUT = MODELS / "u324.pt"
PORTABLE = MODELS / "u324-package.pt"
MODULES = {"view": 237, "short": 313, "score": 321}
CHECKS = {
    237: "2f2465513255db6dc4fbc4ea84954ebaad75492bb704ec632e49bf8eacfedd44",
    313: "e350f4e2ca96fef2805042f7410bbfe3e8cda8e2d97b4603d2d495f3c671fefd",
    321: "c8c9edbb524e190d2d3fe54b4fbaab5e00f69ef9ee3218ed7246577f79073151",
}


def save():
    assert (
        checksum(ORIGIN)
        == "1b5a8271dd8854d06c58a317dc4cdb82c5bc89f36cfa42392a763553874d5a8e"
    )
    assert (
        checksum(PACKAGE)
        == "197524f1470eca1ccdb793662d7f9837fa94cf8f616bdf29b4d6f94180fa68e3"
    )
    for idx, sha in CHECKS.items():
        assert checksum(MODELS / f"u{idx}.pt") == sha
    state = read(ORIGIN)
    assert "history" not in state
    history = {k: read(MODELS / f"u{v}.pt") for k, v in MODULES.items()}
    new = dict(state, history=history)
    package = read(PACKAGE)
    extended = dict(package, core=dict(package["core"], history=history))
    if not OUT.exists():
        torch.save(new, OUT)
    if not PORTABLE.exists():
        torch.save(extended, PORTABLE)
    print("model", checksum(OUT), same(new, read(OUT)), flush=True)
    print("package", checksum(PORTABLE), same(extended, read(PORTABLE)), flush=True)
    assert same(_fixed(new), extended["core"]) > 0
    print(
        "original tensors",
        same(state, {k: v for k, v in read(OUT).items() if k != "history"}),
        flush=True,
    )


def archives():
    for i in range(12):
        with np.load(TEMP / f"interval{i:02}.npz") as f:
            yield f"short-{i}", f["patches"]
    for suite, i, _, _, _, target in cases():
        yield f"{suite}-{i}", np.load(target)


def previous():
    recorded = Path("experiments/unseen/results/u322.log")
    for line in recorded.read_text().splitlines():
        bits = line.split()
        if len(bits) == 4 and bits[0].isdigit() and bits[-1] == "True":
            yield f"short-{bits[0]}", int(bits[2])
        elif len(bits) == 8 and bits[4] == "new":
            yield f"{bits[0]}-{bits[1]}", int(bits[5])


@torch.inference_mode()
def timing():
    net = load(OUT)
    b = net.brain
    history = make_history()
    history.score.load_state_dict(read(MODELS / "u321.pt"))
    assert same(history.state_dict(), b.opportunity.state_dict())
    assert same(tokens().state_dict(), b.idle.state_dict())
    fast = b.initial()[1]
    assert fast.shape == (1, 32)
    count = 0
    for (name, patches), (key, target) in zip(archives(), previous(), strict=True):
        assert name == key and written(b.idle, b.opportunity, patches) == target
        reference = b.initial()[6]
        # Verify the same streaming interface as live control, without rerendering.
        full = torch.zeros(1, 3, 240, 320)
        memory = fast
        for t in range(target + 1):
            full[:, :, 1::4, 1:97:4] = (
                torch.from_numpy(patches[t]).permute(2, 0, 1) / 255
            )
            first = torch.arange(int(t == 0))
            features, reference = b.rest(full, first, reference, None, None)
            x = torch.cat([features, torch.full((1, 1), float(t > 0))], 1)
            y, next_state = b.opportunity(x[:, None], memory)
            write = int(y[0, 0].argmax())
            assert write == int(t in (0, target)), (name, t, target, write)
            memory = next_state * (1 - write)
        count += 1
        print(name, "identical", target, flush=True)
    assert count == 25
    print("timing", count, flush=True)


@torch.inference_mode()
def first():
    net = load(OUT)
    d = protocol()
    old = json.loads((ROOT / "results.json").read_text())
    assert d["weights"] == old["model"] and len(old["rows"]) == 96
    for i, row in enumerate(old["rows"]):
        with np.load(ROOT / f"{i:02}.npz") as f:
            inputs = [f[k] for k in ("top", "wrist", "q")]
        assert [digest(x) for x in inputs] == row["hashes"]
        top, wrist, q = map(torch.from_numpy, inputs)
        event, goal, raw, memory = net(
            text_input(row["command"]), top, wrist, q[None].float(), net.initial()
        )
        assert EVENTS[int(event)] == row["event"]
        assert torch.where(goal[0, 24:] > 0.5)[0].tolist() == row["collection"]
        if row["goal"] is not None:
            assert [
                int(x.argmax()) for x in goal[:, :22].split([4, 6, 4, 8], 1)
            ] == row["goal"]
        p = memory[0][5][0, 6:]
        assert torch.where(p[:4] > 0.5)[0].tolist() == row["parts"]
        assert int(p[4:].argmax()) == row["count"]
        assert raw[0].tolist() == row["output_rad"]
        if (i + 1) % 24 == 0:
            print("identical first", i + 1, flush=True)
    print("passed True", flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["save", "timing", "first"])
    {"save": save, "timing": timing, "first": first}[p.parse_args().task]()
