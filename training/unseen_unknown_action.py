"""U296. Does the unmodified recurrent value head stop when the catalogue is empty?"""

import argparse
from pathlib import Path

import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_alignment import PATH as LAYER
from training.unseen_alternates import DIGEST
from training.unseen_byte_attention import FRESH
from training.unseen_guard_package import same
from training.unseen_joint_package import first_inputs
from training.unseen_six import WEIGHTS as BASE
from training.unseen_texture import read
from training.unseen_unknown import missing

MODEL = BASE.with_name("u296.pt")
SOURCE = "5e0d140a116e037428482114ca657c4ee0ef419259cdf15042eb747959abcc28"


def seal():
    assert checksum(BASE) == SOURCE and checksum(LAYER) == DIGEST
    original = read(BASE)
    if not MODEL.exists():
        state = dict(original, alignment=read(LAYER))
        torch.save(state, MODEL)
        del state
    after = read(MODEL)
    extra = same(after.pop("alignment"), read(LAYER))
    tensors = same(original, after)
    print("model", checksum(MODEL), "base", tensors, "added", extra, flush=True)


def infer(net, prompt, observation):
    event, goal, raw, memory = net(text_input(prompt), *observation, net.initial())
    assert raw.isfinite().all() and raw.shape == (1, 6)
    return event, goal, raw, memory[0][5][0, 6:]


def paraphrase(prompt, i):
    noun = prompt.removeprefix("Собери ").removesuffix(".")
    return FRESH[i % len(FRESH)].format(noun)


@torch.inference_mode()
def run(known):
    prepare()
    seal()
    root = Path("outputs/unseen")
    (music,) = (root / "u223").glob("acceptance-*")
    inputs = [root / "u207" / f"{i:02}.npz" for i in range(5)] + [music / "00.npz"]
    # Hold the two models separately to keep the size of the audit small.
    if known:
        net = load(BASE)
        references = []
        for p in inputs:
            name, obs = first_inputs(p)
            references.append(infer(net, name, obs))
        del net
    net = load(MODEL)
    total = 0
    for i, p in enumerate(inputs):
        name, obs = first_inputs(p)
        correct = 0
        for j in range(6):
            index = 6 * i + j
            request = paraphrase(name if known else missing()[index], index)
            result = infer(net, request, obs)
            event, goal, _raw, inventory = result
            if known:
                ok = all(
                    torch.equal(a, b)
                    for a, b in zip(result, references[i], strict=True)
                )
            else:
                ok = bool(
                    EVENTS[int(event)] == "stop"
                    and goal[:, 24:].sum() == 0
                    and inventory[:4].sum() == 0
                    and inventory[4:].argmax() == 0
                )
            if not ok:
                print(
                    "failure",
                    index,
                    request,
                    EVENTS[int(event)],
                    goal[0, 24:].tolist(),
                    inventory.tolist(),
                    flush=True,
                )
            correct += int(ok)
        print(
            "frame source",
            str(p.parent.parent.name),
            p.name,
            "correct",
            correct,
            flush=True,
        )
        total += correct
    print("known", known, "correct", total, "passed", total == 36, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["known", "absent"])
    run(p.parse_args().task == "known")
