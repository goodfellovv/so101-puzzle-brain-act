"""First-tick diagnostic with a single model across fruits, tales, vegetables and dogs."""

import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import EVENTS, text_input
from evaluate import checksum, write
from library_scene import COMMANDS
from neural_trial import control_tick
from pixel_layout import layout
from reference_policy import load
from reference_scene import ReferenceSim
from reference_setup import MANIFEST as DOGS
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.vegetables import ARCHIVE, MANIFEST
from trio_scene import mix
from unseen_catalogue import compile_cards

CARDS = [(ARCHIVE, MANIFEST), (Path("data/library/dogs.zip"), DOGS)]
BASE = Path("experiments/unseen/results")


@torch.inference_mode()
def run(group):
    prepare()
    weights = MODELS / "u53.pt"
    plan = BASE / "u53-plan.json"
    dest = BASE / "u53b-first.json"
    if dest.exists():
        raise FileExistsError(dest)
    if not weights.exists():
        model = compile_cards(
            torch.load(MODELS / "u43-package.pt", weights_only=True, mmap=True), CARDS
        )
        torch.save(model, weights)
    if not plan.exists():
        write(plan, {"seed": str(secrets.randbits(128)), "weights": checksum(weights)})
    data = json.loads(plan.read_text())
    assert data["weights"] == checksum(weights)
    print(data, flush=True)
    seed = int(data["seed"])
    net = load(weights)
    names = COMMANDS + tuple(
        text for _, path in CARDS for _, text in json.loads(path.read_text())
    )
    inp = torch.cat([text_input(name) for name in names])
    assert torch.equal(net.brain.instruction(inp / 128).argmax(-1), torch.arange(24))
    repair = group == 2
    half = BASE / ("u53-first.json" if repair else "u53b-half.json")
    if group:
        cached = json.loads(half.read_text())
        assert cached["weights"] == data["weights"] and cached["seed"] == data["seed"]
        rows = cached["trials"]
        assert len(rows) == (120 if repair else 90)
        if repair:
            rows = rows[:60]
    else:
        rows = []
    for art, card in enumerate(CARDS):
        if art != (0 if repair else group):
            continue
        env = ReferenceSim(*card)
        try:
            rig = RandomMount(env)
            bounds = env.model.actuator_ctrlrange[env._actuators].T
            for i in range(len(rows), 90 if art == 0 else 120):
                rng = np.random.default_rng([seed, i, 233])
                target = i // 30
                local = min(2, target)
                if local == 2:
                    assert CARDS[target - 2] == card
                    assert net.act.memory.size(0) == 4
                desired = i % 5
                label = i // 5
                ids = mix(rng, local, desired)
                env.bind(ids)
                layout(env, seed, i, None)
                rig.vary(seed, i, shifted=True)
                state, record = control_tick(
                    env, net, inp[label : label + 1], net.initial(), bounds
                )
                top, wrist, _, event, goal, raw, sent = record
                stop = EVENTS[int(event)] == "stop"
                assert raw.shape == (1, 6) and raw.isfinite().all()
                np.testing.assert_array_equal(
                    sent, np.clip(raw[0].numpy().astype(float), *bounds)
                )
                inventory = state[0][5][0, 6:]
                truth = sorted(int(k % 4) for k in ids if k // 4 == local)
                choice = np.flatnonzero(inventory[:4].numpy() > 0.5).tolist()
                number = int(inventory[4:].argmax())
                kit = int(goal[:, 24:].argmax())
                fields = [int(x.argmax()) for x in goal[:, :22].split([4, 6, 4, 8], 1)]
                valid = (
                    stop
                    if not desired
                    else not stop
                    and fields[0] in truth
                    and fields[1:] == [label % 6, 0, fields[0]]
                )
                rows.append(
                    {
                        "index": i,
                        "label": label,
                        "truth": truth,
                        "predicted": choice,
                        "number": number,
                        "kit": kit,
                        "goal": None if stop else fields,
                        "output": raw[0].tolist(),
                        "rgb": [
                            hashlib.sha256(im.numpy()).hexdigest()
                            for im in (top, wrist)
                        ],
                        "correct": bool(
                            kit == target
                            and valid
                            and choice == truth
                            and number == desired
                        ),
                    }
                )
                if (i + 1) % 30 == 0:
                    print(
                        "kit",
                        target,
                        "correct",
                        sum(x["correct"] for x in rows[-30:]),
                        flush=True,
                    )
        finally:
            env.close()
    if group == 0:
        write(half, {**data, "trials": rows})
        return
    if repair:
        rows.extend(cached["trials"][90:])
    assert [r["index"] for r in rows] == list(range(120))
    scores = [sum(x["correct"] for x in rows if x["label"] // 6 == j) for j in range(4)]
    counts = [sum(x["correct"] for x in rows if len(x["truth"]) == j) for j in range(5)]
    passed = (
        min(scores) >= 27
        and sum(scores) >= 114
        and all(r["kit"] == r["label"] // 6 for r in rows)
    )
    print("by kit", scores, "by count", counts, "passed", passed)
    write(dest, dict(**data, kits=scores, counts=counts, passed=passed, trials=rows))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "group",
        type=int,
        choices=[0, 1, 2],
        help="0 and 1 run the full diagnostic. 2 repairs the original mislabeled block.",
    )
    run(**vars(parser.parse_args()))
