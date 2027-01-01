"""One fixed actor and 24 commands across all ordered pairs of four print kits."""

import hashlib
import io
import json
import secrets
from itertools import permutations
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from brain_act.neural import EVENTS, text_input
from evaluate import checksum, write
from library_scene import COMMANDS, inventory, tales
from neural_trial import control_tick
from pixel_layout import layout
from reference_policy import load
from sim import SCENE_PATH
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_sources import TrainingSim
from training.unseen_combined import identical
from training.unseen_grip_data import MODELS
from training.unseen_many import BASE, CARDS
from training.unseen_texture import read
from unseen_catalogue import compile_cards

DIGEST = "8f809387b4cb0c3b632397d397f5757a5da5bf4183bf410ab4fc7151274834ed"


def tiles(kit, cards=CARDS):
    def resize(image):
        return np.asarray(image.convert("RGB").resize((128, 128)))[::-1]

    result = []
    if kit == 0:
        for i in range(24):
            path = SCENE_PATH.parent / "textures" / f"cube_{i // 6}_face_{i % 6}.png"
            with Image.open(path) as im:
                result.append(resize(im))
    elif kit == 1:
        result.extend(resize(im) for im in tales())
    else:
        archive, manifest = cards[kit - 2]
        with ZipFile(archive) as z:
            for n in range(1, 5):
                for label, _ in json.loads(manifest.read_text()):
                    with Image.open(io.BytesIO(z.read(f"{label}{n}.jpg"))) as im:
                        result.append(resize(im))
    return np.stack(result).reshape(4, 6, 128, 128, 3)


def schedule():
    cases = []
    for target in range(4):
        for j, other in enumerate(i for i in range(4) if i != target):
            for face in [2 * j, 2 * j + 1]:
                cases.extend([target, other, face, n] for n in range(5))
    assert len(cases) == 120 and {(i, j) for i, j, _, _ in cases} == set(
        permutations(range(4), 2)
    )
    return cases


def encode_image(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


@torch.inference_mode()
def run():
    prepare()
    weights = MODELS / "u146.pt"
    base = MODELS / "u137-package.pt"
    plan = BASE / "u146-plan.json"
    dest = BASE / "u146-first.json"
    if dest.exists():
        raise FileExistsError(dest)
    assert checksum(base) == DIGEST
    fresh = compile_cards(read(base), CARDS)
    if not weights.exists():
        torch.save(fresh, weights)
    cached = read(weights)
    assert cached.pop("sources") == fresh.pop("sources")
    identical(cached, fresh)
    del cached
    del fresh
    cards = [tiles(k) for k in range(4)]
    hashes = [encode_image(a) for a in cards]
    names = COMMANDS + tuple(
        cmd for _, path in CARDS for _, cmd in json.loads(path.read_text())
    )
    cases = schedule()
    if not plan.exists():
        write(
            plan,
            {
                "seed": str(secrets.randbits(128)),
                "weights": checksum(weights),
                "textures": hashes,
                "cases": cases,
            },
        )
    protocol = json.loads(plan.read_text())
    assert (
        protocol["cases"] == cases
        and hashes == protocol["textures"]
        and checksum(weights) == protocol["weights"]
    )
    print("seed", protocol["seed"], "weights", checksum(weights), flush=True)
    seed = int(protocol["seed"])
    net = load(weights)
    commands = torch.cat([text_input(name) for name in names])
    assert torch.equal(
        net.brain.instruction(commands / 128).argmax(-1), torch.arange(24)
    )
    assert len(net.act.memory) == 4
    env = TrainingSim()
    rows = []

    def rgb(key, face, side):
        assert side == 128
        return cards[key][:, face]

    try:
        rig = RandomMount(env)
        bounds = env.model.actuator_ctrlrange[env._actuators].T
        for i, (target, other, face, n) in enumerate(cases):
            if i % 10 == 0:
                current = (target, other)
                for slot, key in enumerate(current):
                    substitute(env, slot, key, rgb)
            assert current == (target, other)
            rng = np.random.default_rng([seed, i, 495])
            ids = inventory(rng, 0, n)
            env.bind(ids)
            layout(env, seed, i, None)
            rig.vary(seed, i, shifted=True)
            label = target * 6 + face
            state, values = control_tick(
                env, net, commands[label : label + 1], net.initial(), bounds
            )
            top, wrist, _, event, goal, raw, sent = values
            assert raw.shape == (1, 6) and raw.isfinite().all()
            np.testing.assert_array_equal(
                sent, np.clip(raw[0].numpy().astype(float), *bounds)
            )
            stop = EVENTS[int(event)] == "stop"
            if not stop:
                np.testing.assert_array_equal(env.data.ctrl[env._actuators], sent)
            truth = sorted(int(k) for k in ids if k < 4)
            assert len(truth) == n
            values = state[0][5][0, 6:]
            predicted = torch.where(values[:4] > 0.5)[0].tolist()
            count = int(values[4:].argmax())
            kit = int(goal[0, 24:].argmax())
            f = [int(a.argmax()) for a in goal[:, :22].split([4, 6, 4, 8], 1)]
            valid = (
                stop
                if not n
                else not stop and f[0] in truth and f[1:] == [face, 0, f[0]]
            )
            ok = kit == target and valid and predicted == truth and count == n
            rows.append(
                {
                    "index": i,
                    "label": label,
                    "truth": truth,
                    "predicted": predicted,
                    "number": count,
                    "kit": kit,
                    "goal": None if stop else f,
                    "correct": ok,
                    "output": raw[0].tolist(),
                    "rgb": [encode_image(v.numpy()) for v in (top, wrist)],
                }
            )
            if i % 10 == 9:
                print(current, sum(t["correct"] for t in rows[-10:]), flush=True)
    finally:
        env.close()
    scores = [sum(t["correct"] for t in rows if t["label"] // 6 == j) for j in range(4)]
    counts = [sum(t["correct"] for t in rows if len(t["truth"]) == j) for j in range(5)]
    passed = (
        min(scores) >= 27
        and sum(scores) >= 114
        and all(r["kit"] == r["label"] // 6 for r in rows)
    )
    print("kits", scores, "counts", counts, "passed", passed, flush=True)
    write(
        dest, dict(**protocol, kits=scores, counts=counts, passed=passed, trials=rows)
    )


if __name__ == "__main__":
    run()
