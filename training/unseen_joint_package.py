"""U277 and U278. Reload the joint policy and test closed-loop observations offline."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from brain_act.corrective_policy import CorrectiveACT, InvariantPresence, ObservedSquare
from brain_act.neural import text_input
from brain_act.phrase_policy import LocalPhrases
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_byte_attention import FRESH, PATH, predict
from training.unseen_disengagement import net_state
from training.unseen_grip_data import MODELS
from training.unseen_guard_package import FIRST, episode, same
from training.unseen_phrases import input_batch
from training.unseen_texture import read

BASE = MODELS / "u272-package.pt"
OUT = MODELS / "u277-package.pt"
DIGESTS = {
    BASE: "adf5a707d7974f0e50a9cd6bfc2dc5f207ecb44571ab3ce8a9a786058cd96bf2",
    PATH: "b09d3b1817aa2f3f546f33480aa215b33169015bd89c40b7afb05a6f1320cd67",
}


def save():
    for path, digest in DIGESTS.items():
        assert checksum(path) == digest
    if not OUT.exists():
        model = read(BASE)
        assert "language" not in model["core"]
        model["core"]["language"] = read(PATH)
        torch.save(model, OUT)
        del model
    model = read(OUT)
    added = same(model["core"].pop("language"), read(PATH))
    original = same(model, read(BASE))
    print("model", checksum(OUT), "original", original, "additional", added, flush=True)


def serialized(state):
    with TemporaryDirectory() as d:
        path = Path(d) / "policy.pt"
        torch.save(state, path)
        net = load(path)
    assert isinstance(net.act, CorrectiveACT)
    assert isinstance(net.act.visual, ObservedSquare)
    assert isinstance(net.act.visual.presence, InvariantPresence)
    assert isinstance(net.brain.instruction, LocalPhrases)
    assert all(not m.training for m in net.modules())
    return net


def histories():
    deltas = []
    for j in range(4):
        state = net_state(FIRST + j, OUT.stem)
        net = serialized(state)
        if not j:
            actual = predict(net.brain.instruction, state["names"])
            correct = actual == torch.arange(18).repeat_interleave(4)
            print("labels", int(correct.sum()), int(correct[48:].sum()), flush=True)
            assert correct.all()
        del state
        for i in range(3 * j, 3 * j + 3):
            deltas.append(episode(net, i))
        del net
    print(
        "pairs",
        len(deltas) * 56,
        "changed >0.1",
        sum(d > 0.1 for d in deltas),
        "passed",
        len(deltas) == 12 and min(deltas) > 0.1,
        flush=True,
    )


def first_inputs(path):
    row = json.loads(path.with_suffix(".json").read_text())
    assert checksum(path) == row["trace_sha256"]
    with np.load(path) as trace:
        images = [trace[k] for k in ("top0", "wrist0")]
        assert [hashlib.sha256(x.tobytes()).hexdigest() for x in images] == trace[
            "sha256"
        ][0].tolist()
        q = torch.tensor(trace["qpos"][0, :6], dtype=torch.float32)[None]
    return row["command"], (*map(torch.from_numpy, images), q)


def phrases():
    from training.unseen_five import KITS, names
    from unseen_catalogue import compile_cards

    manifest = Path("experiments/unseen/cards/music.json")
    cards = KITS + [(Path("data/unseen/music.zip"), manifest)]
    prompts = names() + tuple(c for _, c in json.loads(manifest.read_text()))
    assert len(prompts) == 36
    state = compile_cards(read(OUT), cards)
    net = serialized(state)
    head = net.brain.instruction
    original = predict(head, state["names"]) == torch.arange(36).repeat_interleave(4)
    del state
    words = [s.removeprefix("Собери ").removesuffix(".") for s in prompts]
    phrases = [pattern.format(word) for word in words for pattern in FRESH]
    assert all(len(s.encode()) <= 96 for s in phrases)
    pred = predict(head, input_batch(phrases))
    scores = (pred == torch.arange(36).repeat_interleave(len(FRESH))).view(6, -1).sum(1)
    print(
        "original",
        int(original.sum()),
        "new",
        scores.tolist(),
        int(scores.sum()),
        flush=True,
    )
    root = Path("outputs/unseen")
    (music,) = (root / "u223").glob("acceptance-*")
    inputs = [root / "u207" / f"{i:02}.npz" for i in range(5)] + [music / "00.npz"]
    pairs = 0
    groups = set()
    for i, p in enumerate(inputs):
        command, obs = first_inputs(p)
        idx = prompts.index(command)
        groups.add(idx // 6)
        reference = net(text_input(command), *obs, net.initial())[:3]
        for j in (2 * i, 2 * i + 1):
            test = phrases[idx * len(FRESH) + j]
            output = net(text_input(test), *obs, net.initial())[:3]
            pairs += all(
                torch.equal(x, y) for x, y in zip(reference, output, strict=True)
            )
        print("kit", idx // 6, "matched so far", pairs, flush=True)
    assert groups == set(range(6))
    print(
        "pairs",
        pairs,
        "passed",
        bool(
            original.all()
            and scores.sum() >= 420
            and scores.min() >= 68
            and pairs == 12
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("build", "histories", "phrases"))
    task = parser.parse_args().task
    prepare()
    save()
    if task == "histories":
        histories()
    if task == "phrases":
        phrases()


if __name__ == "__main__":
    main()
