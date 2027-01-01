"""Offline return-based fitting of a few jaw rows of ACT's learned chunk projection."""

import argparse

import numpy as np
import torch

from evaluate import checksum
from expert.expert import get_state, set_state
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import proposal, setup
from training.float_teacher import measure
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_release_sweep import cases, test
from training.unseen_release_views import DEST
from training.unseen_sensed import sample, scenes


def variations(keys, layer):
    # All four alternatives live in weight space. These rows are unused before
    # the placements in the training corpus. The simultaneous servo receives no
    # label for the row, no trajectory position or timing schedule at runtime.
    log = np.load("data/closed/attention.npy", mmap_mode="r")
    original = layer.weight.detach().clone()
    yield original
    for target in (
        [0.08] * 3,
        [0.18] * 3,
        [0.25] * 3,
        [-0.10, -0.01, 0.08, 0.17, 0.25, 0.25],
    ):
        ix = keys[72 - len(target) : 72].numpy()
        assert np.all(np.isin(ix, log[4400:, 0]))
        assert not np.isin(log[:4400, 0], ix).any()
        updated = original.clone()
        for code in np.unique(ix):
            examples = log[log[:, 0] == code, 6]
            assert np.all(examples < -0.174)
            (requested,) = set(np.array(target)[ix == code])
            gain = float((examples * requested).sum() / (examples**2).sum())
            updated[6 * code + 5] *= gain
        yield updated


def relax(keys, layer):
    log = np.load("data/closed/attention.npy", mmap_mode="r")
    original = layer.weight.detach().clone()
    yield original
    code = int(keys[72])
    examples = log[log[:, 0] == code, 6]
    assert not np.any(log[:4400, 0] == code)
    assert np.allclose(examples, 0.285, atol=0.00005)
    for requested in (0.294, 0.296, 0.298, 0.300):
        updated = original.clone()
        gain = float((examples * requested).sum() / (examples**2).sum())
        updated[6 * code + 5] *= gain
        yield updated


def uniform(env, archive, act, keys):
    for i, code, c, site, face, mask, truth, err, motion in cases(env, archive, act):
        yield (
            i,
            code,
            c,
            site,
            face,
            mask,
            truth,
            err,
            motion,
            torch.tensor([[truth + err]], dtype=torch.float32),
        )


def camera(env, archive, act, keys):
    poses = np.load(DEST / "poses.npy")
    scores = np.load(DATA / "u32-depth.npy")
    for i, code, site, face, mask, idx in scenes(act):
        c = code // 9
        truth = setup(env, archive, sample(i), c, site, code, face, mask, idx)
        np.testing.assert_array_equal(env.data.qpos, poses[i])
        shift = torch.tensor([[scores[i]]], dtype=torch.float32)
        motion = proposal(act, code, site, shift, keys)
        yield (
            i,
            code,
            c,
            site,
            face,
            mask,
            truth,
            float(scores[i]) - truth,
            motion,
            shift,
        )


def settle(env, y, site, c, face, mask):
    for cmd in np.clip(y, *env.model.actuator_ctrlrange.T):
        env.step(cmd, render=False, telemetry=False)
    for _ in range(12):
        env.advance(telemetry=False)
    hit, delta = measure(env, c, site, face, 0)
    safe = all(measure(env, j, site, 0, 0)[0] for j in range(4) if mask & (1 << j))
    return [*delta, float(safe), float(hit and safe), 0.0, 0.0, 0.0]


def assess(array, dev):
    missed = (1 - array[..., -4]).sum(0)
    damage = (1 - array[..., -5]).sum(0)
    high = np.quantile(np.linalg.norm(array[..., -8:-6], axis=-1), 0.95, axis=0)
    shift = (np.linalg.norm(array[..., -3:-1], axis=-1) > 3).sum(0)
    if dev:
        passed = (
            (missed <= missed[0])
            & (damage <= damage[0])
            & ((missed + 2 <= missed[0]) | (high <= 0.95 * high[0]))
        )
    else:
        passed = (
            (missed <= 0.85 * missed[0])
            & (missed[0] > 0)
            & (damage <= damage[0])
            & (high <= high[0])
            & (shift <= shift[0] + 1)
        )
    print(
        "errors",
        missed,
        "damage",
        damage,
        "p95",
        high.round(4),
        "drift",
        shift,
        "passed",
        passed,
        flush=True,
    )
    return min(
        np.flatnonzero(passed),
        key=lambda j: (missed[j], damage[j], high[j]),
        default=None,
    )


@torch.inference_mode()
def run(dev, opening=False):
    prepare()
    label = "u155" if opening else "u151"
    dest = DATA / (
        ("u155-dev.npy" if opening else "u152.npy") if dev else label + ".npy"
    )
    saved = MODELS / (label + ".pt")
    assert not dest.exists() and (dev or not saved.exists())
    act = load(MODELS / "u146.pt").act
    layer = act.decoder.queries
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    models = list((relax if opening else variations)(keys, layer))
    if dev:
        stored = torch.load(saved, weights_only=True)
        assert any(torch.equal(stored, v) for v in models[1:])
        models = [models[0], stored]
    for m in models[1:]:
        assert torch.equal(
            m.view(-1, 6, m.size(1))[:, :5], models[0].view(-1, 6, m.size(1))[:, :5]
        )
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        with np.load("data/D048.npz" if dev else "data/D040.npz") as archive:
            inputs = (camera if dev else uniform)(env, archive, act, keys)
            for i, code, c, site, face, mask, truth, err, base, shift in inputs:
                for cmd in np.clip(base[:65], *env.model.actuator_ctrlrange.T):
                    env.step(cmd, render=False, telemetry=False)
                snap = get_state(env)
                rows = []
                for j, weight in enumerate(models):
                    layer.weight.copy_(weight)
                    y = proposal(act, code, site, shift, keys)
                    np.testing.assert_array_equal(y[:, :5], base[:, :5])
                    first, last = (72, 73) if opening else (66, 72)
                    np.testing.assert_array_equal(y[:first], base[:first])
                    np.testing.assert_array_equal(y[last:], base[last:])
                    if j > 0:
                        assert (
                            np.abs(y[first:last, 5] - base[first:last, 5]) > 0.006
                        ).any()
                    if j == 0:
                        np.testing.assert_array_equal(y, base)
                    set_state(env, snap)
                    stats = (
                        settle(env, y[65:], site, c, face, mask)
                        if dev
                        else test(env, y[65:118], site, c, face, mask)
                    )
                    rows.append([i, code, *site, mask, face, truth, err, j, *stats])
                layer.weight.copy_(models[0])
                records.append(rows)
                if (i + 1) % 32 == 0:
                    np.save(dest.with_suffix(".tmp.npy"), records)
                    print(i + 1, "states", flush=True)
    finally:
        env.close()
    assert len(records) == (384 if dev else 192)
    dest.with_suffix(".tmp.npy").rename(dest)
    scores = np.array(records)[:, :, 9:]
    print(
        "different", np.any(scores[:, 1:] != scores[:, :1], axis=2).sum(0), flush=True
    )
    best = assess(np.array(records), dev)
    if not dev and best is not None:
        torch.save(models[best], saved)
        print("chosen", best, checksum(saved), flush=True)
    print("passed", best is not None, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--opening", action="store_true")
    run(**vars(p.parse_args()))
