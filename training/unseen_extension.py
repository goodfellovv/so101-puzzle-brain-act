"""Install only validated top-view, return and decision weights from U137."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import text_input
from evaluate import checksum
from neural_trial import control_tick
from reference_policy import build
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.trio_projection import encode, rows
from training.trio_sources import TrainingSim
from training.unseen_coherence import reference
from training.unseen_disengagement import COMMAND, PRINT, net_state, setup
from training.unseen_exit_rgb import BASE, KEY
from training.unseen_grip_data import DATA, MODELS
from training.unseen_pairs_review import painted
from training.unseen_set_check import CONFIG
from training.unseen_texture import read

LOG = Path("experiments/unseen/results")
OUT = MODELS / "u191-package.pt"


def passed(key):
    path = LOG / (key + ".log")
    return path.is_file() and any(
        line.endswith("passed True") for line in path.read_text().splitlines()[-5:]
    )


def selected():
    assert passed("u179") and passed("u180")
    field = "u189" if passed("u189") and passed("u190") else "u179"
    motor = None
    for study, source in (("u184", "u175"), ("u188", "u186")):
        if passed(study):
            report = json.loads(
                (Path("experiments/unseen") / study / "summary.json").read_text()
            )
            assert (
                report["source"] == BASE
                and report["passed"]
                and report["trained"] == source
            )
            assert report["sha256"] == checksum(MODELS / (source + ".pt"))
            motor = source
    return field, motor, passed("u182") and passed("u183")


def package(field, motor, utility):
    source = MODELS / "u137-package.pt"
    assert checksum(source) == BASE
    result = read(source)
    core = result["core"]
    core["top_field"] = read(MODELS / (field + ".pt"))
    assert torch.equal(core["top_field"][:, : core["field"].size(1)], core["field"])
    if motor:
        weight = read(MODELS / (motor + ".pt"))
        assert core["base"][KEY].shape == weight.shape and weight.isfinite().all()
        core["base"][KEY] = weight
    if utility:
        core["utility"] = read(MODELS / "u182.pt")
    return result


def same(before, after, motor, utility):
    a = before.state_dict()
    b = after.state_dict()
    if utility:
        b = {
            k.replace("brain.outcome.base.", "brain.outcome."): v
            for k, v in b.items()
            if not k.startswith("brain.outcome.confidence.")
        }
    assert a.keys() == b.keys()
    expected = {"brain.view.field"}
    if motor:
        expected.add(KEY)
    diff = {k for k in a if not torch.equal(a[k], b[k])}
    assert diff == expected, diff
    assert torch.equal(before.act.attention.field, after.act.attention.field)
    print(
        "verified shared tensors",
        len(a) - len(diff),
        "changes",
        sorted(diff),
        flush=True,
    )


def inventory(brain, field, all_images):
    groups, first, key = (
        (6, 4010142, "u190") if field == "u189" else (8, CONFIG["first"], "u180")
    )
    ref = np.load(DATA / (key + ".npy"))
    project = read(MODELS / "u137-package.pt")["projections"][0]
    scores, indices = [], []
    for g in range(groups):
        images = reference(first + g, painted)
        brain.view.appearance.keys[48:].copy_(encode(F.linear(rows(images), project)))
        for start in range(100 * g, 100 * g + (100 if all_images else 20), 20):
            pics = torch.from_numpy(
                np.load(
                    Path("outputs/unseen", key, f"views-{start:04d}.npy"), mmap_mode="c"
                )
            )
            for k, frame in enumerate(pics.split(2)):
                top = frame.permute(0, 3, 1, 2).float() / 255
                grid, white, _ = brain.adapt.grid(
                    top, brain.adapt.initial().expand(len(frame), -1)
                )
                rgb = brain.adapt.sample(top, grid, white)
                collection = torch.eye(3)[2:].expand(len(frame), -1)
                where = brain.scan(rgb, collection)
                ix = start + 2 * k + np.arange(len(frame))
                estimate = torch.cat(
                    [(where[:, 6:10] > 0.5).long(), where[:, 10:].argmax(1, True)], 1
                )
                np.testing.assert_array_equal(estimate.numpy(), ref[ix, -5:])
                scores.append(where[:, 6:10].clone())
                indices.extend(ix)
        print(g + 1, "groups, matching inventory", len(indices), flush=True)
    return torch.cat(scores), torch.from_numpy(ref[indices, :4]).bool()


def verify_motion(a, b):
    env = TrainingSim()
    try:
        rig = RandomMount(env)
        env.register(0, PRINT)
        setup(env, rig, 0)
        bounds = env.model.actuator_ctrlrange[env._actuators].T
        cmd = text_input(COMMAND)
        state = a.initial()
        captured = []
        hook = a.act.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs)
        )
        try:
            for _ in range(60):
                state, values = control_tick(env, a, cmd, state, bounds)
                _, wrist, q, _, goal, raw, _ = values
                image, joints, request, memory = captured.pop()
                torch.testing.assert_close(
                    image, wrist.permute(2, 0, 1)[None].float() / 255, rtol=0, atol=0
                )
                assert torch.equal(joints, q) and torch.equal(request, goal)
                proposal, other = b.act(image, joints, request, memory)
                torch.testing.assert_close(proposal, raw, rtol=0, atol=0)
                for s, t in zip(state[1], other, strict=True):
                    torch.testing.assert_close(s, t, rtol=0, atol=0)
        finally:
            hook.remove()
        print(
            "matched motor outputs for 60 equal live wrist, joint and goal inputs",
            flush=True,
        )
    finally:
        env.close()


def save(cfg):
    assert not OUT.exists()
    print("components", cfg, flush=True)
    torch.save(package(**cfg), OUT)
    print("package", checksum(OUT), flush=True)


@torch.inference_mode()
def run():
    prepare()
    field, motor, utility = selected()
    cfg = {"field": field, "motor": motor, "utility": utility}
    before = build(net_state(PRINT, "u137-package"))
    temp = net_state(PRINT, "u137-package")
    source = package(**cfg)["core"]
    for k in ("top_field", "base", "utility"):
        if k in source:
            temp[k] = source[k]
    after = build(temp)
    same(before, after, motor, utility)
    p, t = inventory(after.brain, field, utility)
    if utility:
        from training.unseen_utility import metric

        a, b = [metric(m.brain.outcome, p, t) for m in (before, after)]
        print("recurrent control", a, b, flush=True)
        cfg["utility"] = all(y <= x for x, y in zip(a, b, strict=True))
    verify_motion(before, after)
    save(cfg)
    (DATA / "u191.json").write_text(json.dumps(cfg, indent=2) + "\n")
    actual = build(net_state(PRINT, "u191-package"))
    same(before, actual, motor, cfg["utility"])
    print("passed True", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args()
    if args.rebuild:
        prepare()
        save(json.loads((DATA / "u191.json").read_text()))
    else:
        run()
