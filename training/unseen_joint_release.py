"""U221. Install validated projection and optional overhead return weights for U205."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import text_input
from evaluate import checksum
from expert.kinematics import has_grasp
from neural_trial import control_tick
from pixel_layout import layout
from reference_policy import build
from sim import CUBES
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_sources import TrainingSim
from training.unseen_approach import check, keys
from training.unseen_disengagement import COMMAND, net_state
from training.unseen_extension import KEY, passed
from training.unseen_far_lift import BASE, WEIGHT
from training.unseen_grip_data import DATA, MODELS
from training.unseen_return import FITTED
from training.unseen_texture import read

SOURCE = MODELS / "u205-package.pt"
OUTPUT = MODELS / "u221-package.pt"
CONFIG = DATA / "u221.json"
PROJECTION = MODELS / "u216.pt"
SEED = 8914176


def compile_package(rest):
    assert checksum(SOURCE) == BASE and checksum(PROJECTION) == WEIGHT
    model = read(SOURCE)
    params = model["core"]["base"]
    proj = read(PROJECTION)
    check(params[KEY], proj, keys())
    params[KEY] = proj
    if rest:
        assert checksum(FITTED) == rest
        for key, value in read(FITTED).items():
            target = "brain.idle." + key
            assert params[target].shape == value.shape
            params[target] = value
    return model


def save(rest):
    assert not OUTPUT.exists()
    torch.save(compile_package(rest), OUTPUT)
    print("package", checksum(OUTPUT), "idle", rest, flush=True)


def changed(base, registered, rest):
    first = base.state_dict()
    second = registered.state_dict()
    assert first.keys() == second.keys()
    diff = {k for k in first if not torch.equal(first[k], second[k])}
    expected = {KEY}
    if rest:
        expected.update("brain.idle." + k for k in read(FITTED))
    print("changed", sorted(diff), "unchanged", len(first) - len(diff), flush=True)
    assert diff == expected


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    else:
        for x, y in zip(a, b, strict=True):
            same(x, y)


def verify(env, rig, model, other, i):
    env.bind(np.arange(4))
    layout(env, SEED, i, None)
    rig.vary(SEED, i, shifted=True)
    limits = env.model.actuator_ctrlrange[env._actuators].T
    face = (0, 2, 5)[i]
    token = text_input(COMMAND if face == 0 else f"Собери узор {face + 1}.")
    captured = []

    def record(module, args, out):
        captured.append((module, args, out))

    hooks = [m.register_forward_hook(record) for m in (model.brain, model.act)]
    state = model.initial()
    held = np.zeros(4, dtype=int)
    longest = held.copy()
    valid = True
    try:
        for tick in range(220):
            state, values = control_tick(env, model, token, state, limits)
            top, wrist, q, event, goal, raw, sent = values
            (m1, b, brain), (m2, a, motor) = captured
            captured.clear()
            assert m1 is model.brain and m2 is model.act
            assert torch.equal(top.permute(2, 0, 1)[None].float() / 255, b[1])
            assert torch.equal(wrist.permute(2, 0, 1)[None].float() / 255, a[0])
            assert torch.equal(q, a[1]) and torch.equal(goal, a[2])
            same(brain, other.brain(*b))
            same(motor, other.act(*a))
            assert torch.equal(raw, motor[0]) and raw.isfinite().all()
            assert torch.equal(event, brain[0])
            np.testing.assert_array_equal(
                sent, np.clip(raw[0].numpy().astype(float), *limits)
            )
            if tick == 0:
                piece = int(goal[0, :4].argmax())
                valid = (
                    int(goal[0, 4:10].argmax()) == face
                    and int(goal[0, 24:].argmax()) == 2
                )
            bodies = [env.data.body(k) for k in CUBES]
            lifted = np.array([v.xpos[2] > 0.055 and has_grasp(env, v) for v in bodies])
            held = (held + 1) * lifted
            longest = np.maximum(longest, held)
    finally:
        for hook in hooks:
            hook.remove()
    passed = bool(
        valid and longest[piece] >= 3 and np.delete(longest, piece).max() == 0
    )
    print(
        i,
        "calls",
        tick + 1,
        "selected",
        piece,
        "contact",
        longest,
        "passed",
        passed,
        flush=True,
    )
    return passed


@torch.inference_mode()
def run():
    assert all(passed(k) for k in ("u205", "u216", "u217", "u220"))
    report = json.loads(Path("experiments/unseen/u220/summary.json").read_text())
    assert report["weights"] == [BASE, WEIGHT] and report["passed"]
    assert not CONFIG.exists() and not OUTPUT.exists()
    rest = checksum(FITTED) if passed("u218") and passed("u219") else None
    changed_names = False
    env = TrainingSim()
    rig = RandomMount(env)
    wins = 0
    try:
        for i in range(3):
            seed = 418976 + i
            env.register(0, seed)
            before = build(net_state(seed, "u205-package"))
            installed = net_state(seed, "u205-package")
            installed["base"] = compile_package(rest)["core"]["base"]
            after = build(installed)
            if not changed_names:
                changed(before, after, rest)
                changed_names = True
            before.act.decoder.queries.weight.copy_(read(PROJECTION))
            if rest:
                before.brain.idle.load_state_dict(read(FITTED))
            wins += verify(env, rig, after, before, i)
            del before, after, installed
    finally:
        env.close()
    if wins >= 2:
        save(rest)
        CONFIG.write_text(json.dumps({"rest": rest}, indent=2) + "\n")
    print("passed", wins >= 2, flush=True)


if __name__ == "__main__":
    prepare()
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    if parser.parse_args().rebuild:
        save(**json.loads(CONFIG.read_text()))
    else:
        run()
