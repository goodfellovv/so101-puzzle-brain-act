"""U199. Compare original and conditioned ACT on identical withheld wrist images."""

import argparse

import numpy as np
import torch

from brain_act.modulation import ModulatedFocus
from evaluate import checksum
from reference_policy import build
from training.kit_data import prepare
from training.unseen_coherence import batches, render
from training.unseen_coherence_fit import TEST
from training.unseen_disengagement import PRINT, net_state
from training.unseen_focus import features
from training.unseen_grip_data import DATA, MODELS
from training.unseen_neighbor_check import predict
from training.unseen_texture import read

FROZEN = "bc173563a52dd73ccbaf11b2df184ee3e2583d0cd9a8128f65fa0ec1df93e02f"
U191 = "9f6819ea82693544b727f066e3dcb4100d17de5a7f1c1c4433c37ac142375d18"


def summarize(data, free):
    idx = np.arange(len(data))[:, None]
    edge = (idx % 8 >= 4) & (np.arange(4)[None] == 3)
    assert free.shape == edge.shape and free.sum() == 1440
    assert (edge & free).sum() == 288
    valid = True
    for name, mask, ratio in [
        ("all", free, 0.9),
        ("edge", edge & free, 0.85),
        ("rest", ~edge & free, None),
        ("near", free & (idx % 4 != 0), None),
    ]:
        pos, angle = np.moveaxis(data[mask], -1, 0)
        errors = ((pos >= 3) | (angle >= 10)).sum(0)
        gross = (pos > 10).sum(0)
        p95 = np.quantile(pos, 0.95, axis=0)
        print(name, mask.sum(), "errors", errors, "gross", gross, "p95", p95.round(4))
        valid &= bool(gross[1] <= gross[0])
        if ratio is not None:
            valid &= bool(errors[0] and errors[1] <= ratio * errors[0])
    print("passed", valid, flush=True)


@torch.inference_mode()
def check():
    prepare()
    dest = DATA / "u199.npz"
    assert not dest.exists()
    assert checksum(MODELS / "u191-package.pt") == U191
    assert checksum(MODELS / "u193.pt") == FROZEN
    act = build(net_state(PRINT, "u191-package")).act
    base = act.focus
    new = ModulatedFocus(base, read(MODELS / "u193.pt")).eval()
    records = []
    seen = 0
    for frames, y in batches(act, TEST):
        a, b, c = frames.float().permute(0, 1, 4, 2, 3).unbind(1)
        grid, color, _ = act.adapt.grid(a / 255, act.adapt.initial().expand(len(a), -1))
        pair = torch.stack([act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1)
        scene = (act.attention.fuse(pair) - 0.55) * 3
        z, q, d, truth = features(act, scene, y)
        prior = base.branches(z, q, d)
        proposed = new.experts(z, q, d, prior)
        torch.testing.assert_close(proposed[:, 2:], prior[:, 2:], rtol=0, atol=0)
        estimates = []
        for detail, module in [(prior, base), (proposed, new)]:
            distance = (detail[:, :2] - truth[:, :2]).norm(dim=1) * 4
            angle = torch.atan2(detail[:, 3], detail[:, 2])
            delta = angle - 4 * y[:, :, 3].flatten()
            yaw = delta.cos().clamp(-1, 1).acos() * 45 / torch.pi
            forecast = torch.stack([distance, yaw], -1).unflatten(0, (len(y), 4))
            if seen % 48 == 0:
                act.focus = module
                obs = []
                hook = module.register_forward_hook(
                    lambda m, x, out, record=obs: record.append(out)
                )
                try:
                    direct = predict(act, frames, y)[:, :, 1:]
                finally:
                    hook.remove()
                    act.focus = base
                assert len(obs) == 1
                torch.testing.assert_close(obs[0], detail)
                torch.testing.assert_close(direct, forecast, atol=0.001, rtol=0.0001)
            estimates.append(forecast)
        records.append((torch.stack(estimates, 2), y[:, :, 5] == 0))
        seen += len(y)
        if seen % 48 == 0:
            print("images compared", seen, flush=True)
    data, free = [torch.cat(a).numpy() for a in zip(*records, strict=True)]
    assert data.shape == (576, 4, 2, 2) and np.isfinite(data).all()
    np.savez_compressed(dest, metrics=data, free=free)
    summarize(data, free)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    if p.parse_args().render:
        prepare()
        render(TEST, train=False)
    else:
        check()
