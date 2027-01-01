"""Offline U168/U169. Fit the arm readout by paired physical placement returns."""

import argparse

import numpy as np
import torch

from evaluate import checksum
from expert.expert import get_state, set_state
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.closed_outcome import proposal
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_pressure import assess, camera, settle, uniform
from training.unseen_release_sweep import test


def proposals(keys, layer):
    """Reuse the latent-to-action basis. No changes to the learned attention policy."""
    ref = layer.weight.detach().clone()
    yield ref
    view = ref.view(-1, 6, ref.size(-1))
    seq = keys[58:71]
    log = np.load("data/closed/attention.npy", mmap_mode="r")
    assert not np.isin(log[:4400, 0], seq).any()
    assert len(seq.unique()) == len(seq)
    assert torch.isin(keys, seq[1:-1]).sum() == 11
    for extra in range(1, 5):
        phase = (torch.arange(1, 12) * (12 / (12 - extra))).clamp(max=12)
        i, j = phase.floor().long(), phase.ceil().long()
        out = ref.clone()
        query = out.view_as(view)
        query[seq[1:-1], :5] = torch.lerp(
            view[seq[i], :5], view[seq[j], :5], (phase - i)[:, None, None]
        )
        assert torch.equal(view[:, 5], query[:, 5])
        yield out


@torch.inference_mode()
def run(dev=False):
    prepare()
    dest = DATA / ("u169.npy" if dev else "u168.npy")
    saved = MODELS / "u168.pt"
    assert not dest.exists() and (dev or not saved.exists())
    act = load(MODELS / "u146.pt").act
    layer = act.decoder.queries
    keys = torch.tensor(np.load("data/closed/attention.npy")[-130:, 0]).long()
    models = list(proposals(keys, layer))
    if dev:
        chosen = torch.load(saved, weights_only=True)
        assert any(torch.equal(chosen, v) for v in models[1:])
        models = [models[0], chosen]
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        with np.load("data/D048.npz" if dev else "data/D040.npz") as archive:
            inputs = (camera if dev else uniform)(env, archive, act, keys)
            for i, code, c, site, face, mask, truth, err, base, shift in inputs:
                for u in np.clip(base[:59], *env.model.actuator_ctrlrange.T):
                    env.step(u, render=False, telemetry=False)
                snap = get_state(env)
                rows = []
                for j, weight in enumerate(models):
                    layer.weight.copy_(weight)
                    y = proposal(act, code, site, shift, keys)
                    np.testing.assert_array_equal(y[:59], base[:59])
                    np.testing.assert_array_equal(y[70:], base[70:])
                    np.testing.assert_array_equal(y[:, 5], base[:, 5])
                    if j == 0:
                        np.testing.assert_array_equal(y, base)
                    set_state(env, snap)
                    for u in np.clip(y[59:65], *env.model.actuator_ctrlrange.T):
                        env.step(u, render=False, telemetry=False)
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
    array = np.array(records)
    if not dev:
        np.testing.assert_allclose(
            array[:, 0], np.load(DATA / "u151.npy")[:, 0], atol=1e-8, rtol=0.0
        )
    best = assess(array, dev)
    if not dev and best is not None:
        torch.save(models[best], saved)
        print("chosen", best, checksum(saved), flush=True)
    print("passed", best is not None, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    run(**vars(p.parse_args()))
