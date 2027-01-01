"""U185-U188. Withdrawal learning on contacts at all four distance ranks."""

from argparse import ArgumentParser

import numpy as np
import torch

from evaluate import checksum
from floating_scene import remove_tape
from reference_policy import load
from sim import Sim
from training.kit_data import prepare
from training.unseen_exit import collect, metrics
from training.unseen_exit_clear import candidates, completed, evaluate
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


def data(env, act):
    dest = DATA / "u185.npz"
    if not dest.exists():
        collect(env, act, 5358061, 160, dest, ranked_from=0)
    with np.load(DATA / "u174.npz") as a, np.load(dest) as b:
        x, y = a["snap"][:, 1:6], b["snap"][:, 1:6]
        new = ((y < x.min(0)) | (y > x.max(0))).any(0)
        print(
            "new range", new, "groups", np.bincount(b["indices"][:, 0] % 4, minlength=4)
        )
        print("passed", bool(len(y) >= 32 and new.sum() >= 2))


def merge(first, second):
    # Use the same demonstrated resting posture even when a baseline motor
    # struggle left an atypical final state. The first 39 rows of the shared
    # demonstration are indexed by the same frozen attention codes.
    all_snaps = np.concatenate([first["snap"], second["snap"]])
    return {
        "snap": all_snaps,
        **{f"actions{i}": first["actions0"] for i in range(len(all_snaps))},
    }


def fit(env, act):
    path = MODELS / "u186.pt"
    assert not path.exists()
    with np.load(DATA / "u174.npz") as a, np.load(DATA / "u185.npz") as b:
        both = merge(a, b)
        gen = candidates(env, act, both)
        base, new = next(gen), next(gen)
        models = [
            base,
            new,
            *(torch.lerp(base, new, gamma) for gamma in (0.9, 0.75, 0.6)),
        ]
        results = [evaluate(env, act, models, d) for d in (a, b)]
        for label, seq in zip(("outer", "ranked"), results, strict=True):
            np.save(DATA / f"u186-{label}.npy", seq)
    winners = []
    for j in range(1, len(models)):
        valid = True
        total = 0
        for seq in results:
            old, trained = seq[0], seq[j]
            a, b = [metrics(y[:, :5]) for y in (old, trained)]
            valid &= bool(a[2] and 2 * b[2] <= a[2] and b[1] <= a[1] and b[5] == 0)
            valid &= bool(completed(trained)[completed(old)].all())
            total += int(b[2])
        if valid:
            winners.append(
                (total, np.concatenate([y[j, :, 2] for y in results]).mean(), j)
            )
    if winners:
        j = min(winners)[2]
        torch.save(models[j], path)
        print("chosen", j, checksum(path))
    print("passed", bool(winners), flush=True)


def validate(env, act):
    path = DATA / "u187.npz"
    if not path.exists():
        collect(env, act, 7209371, 192, path, ranked_from=96)
    base = act.decoder.queries.weight.clone()
    models = [base, read(MODELS / "u186.pt")]
    with np.load(path) as src:
        results = evaluate(env, act, models, src)
        np.save(DATA / "u187.npy", results)
        outer = src["indices"][:, 0] < 96
    ok = True
    for name, ids in (
        ("outer", outer),
        ("ranked", ~outer),
        ("both", np.ones_like(outer)),
    ):
        old, new = results[:, ids]
        a, b = [metrics(y[:, :5]) for y in (old, new)]
        kept = completed(new)[completed(old)].all()
        print(name, a, b, "retained", kept)
        ok &= bool(
            a[2] > 0
            and b[2] <= (0.5 if name == "both" else 0.75) * a[2]
            and b[1] <= a[1]
            and b[5] == 0
            and kept
        )
    print("passed", ok, flush=True)


@torch.inference_mode()
def run(task):
    prepare()
    if task == "camera":
        from training.unseen_exit_rgb import run as camera

        camera(wide=True)
        return
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    act = load(MODELS / "u146.pt").act
    try:
        {"data": data, "fit": fit, "validate": validate}[task](env, act)
    finally:
        env.close()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("task", choices=["data", "fit", "validate", "camera"])
    run(p.parse_args().task)
