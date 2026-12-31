"""Offline diagnostic only. Replay visual decisions with ideal regrasp transitions."""

from pathlib import Path

import numpy as np
import torch

from brain_act.kit import load
from evaluate import checksum, write
from library_scene import ROOT
from reference_policy import feature
from training.float_route import incidence
from training.kit_data import OUT, prepare
from training.train_brain import ALL, BASES, token

SEED = 37982
VARIANTS = 64
MARKS = ("ok", "wrong_release", "cycle", "over_budget", "missing")


def bench(policy, observed):
    """The same fragment, direction and observation variant give the same reading."""
    moves, _, terminal = incidence()
    transform = np.array([[token(p @ b) for b in BASES] for p in ALL])
    cell, wanted, start, slot = np.indices((4, 6, 24, VARIANTS)).reshape(4, -1)
    actual = start.copy()
    memory = np.full_like(cell, 3)
    result = np.full_like(cell, MARKS.index("over_budget"))
    live = np.ones_like(cell, dtype=bool)
    visited = np.zeros((len(cell), 24, 4), dtype=bool)
    # Eight reorientations followed by one chance to release.
    for step in range(9):
        idx = np.flatnonzero(live)
        repeated = visited[idx, actual[idx], memory[idx]]
        result[idx[repeated]] = MARKS.index("cycle")
        live[idx[repeated]] = False
        idx = idx[~repeated]
        visited[idx, actual[idx], memory[idx]] = True
        read = observed[cell[idx], actual[idx], slot[idx]]
        invalid = read < 0
        result[idx[invalid]] = MARKS.index("missing")
        live[idx[invalid]] = False
        idx, read = idx[~invalid], read[~invalid]
        intent = transform[read, wanted[idx]]
        command = policy[cell[idx], intent, memory[idx]]
        end = command >= 3
        done, rotate = idx[end], idx[~end]
        correct = (memory[done] < 3) & (
            transform[actual[done], wanted[done]]
            == np.asarray(terminal)[command[end] - 3]
        )
        result[done] = np.where(
            correct, MARKS.index("ok"), MARKS.index("wrong_release")
        )
        live[done] = False
        if step < 8:
            actual[rotate] = moves[actual[rotate], command[~end]]
            memory[rotate] = command[~end]
    return {name: int((result == i).sum()) for i, name in enumerate(MARKS)}


def mapping(act):
    o, f = torch.cartesian_prod(torch.arange(24), torch.arange(6)).T
    scores = act.contact.intent(torch.cat([torch.eye(6)[f], torch.eye(24)[o]], 1))
    truth = torch.tensor([[token(v @ w) for w in BASES] for v in ALL])
    torch.testing.assert_close(scores.argmax(1).reshape(24, 6), truth)
    c, r, h = torch.cartesian_prod(torch.arange(4), torch.arange(24), torch.arange(4)).T
    return (
        act.policy(torch.eye(24)[r], torch.eye(4)[c], torch.eye(4)[h])
        .argmax(1)
        .reshape(4, 24, 4)
        .numpy()
    )


@torch.inference_mode()
def run():
    prepare()
    paths = [
        OUT / "k39.pt",
        OUT / "k56.pt",
        ROOT / "held-1.pt",
        ROOT / "dogs-held-1.pt",
    ]
    model = load(paths[0])
    refs = torch.load(paths[1], weights_only=True, map_location="cpu", mmap=True)
    policy = mapping(model.act)
    for k, v in model.act.policy.state_dict().items():
        torch.testing.assert_close(v, refs["base"]["act.policy." + k], rtol=0, atol=0)
    exact = np.broadcast_to(np.arange(24)[None, :, None], (4, 24, VARIANTS))
    control = bench(policy, exact)
    if control["ok"] != 4 * 6 * 24 * VARIANTS:
        raise ValueError(f"Incorrect ideal control {control}")
    print("ideal", control)
    report = {
        "seed": SEED,
        "digests": {str(p): checksum(p) for p in paths},
        "ideal": control,
        "kits": [],
    }
    rng = np.random.default_rng(SEED)
    for kit in range(3):
        data, _, targets = torch.load(paths[2 + int(kit == 2)], weights_only=True)
        keep = targets[:, 2].long() // 4 == kit
        rgb, labels = data[keep], targets[keep]
        answer = labels[:, 0].long()
        piece = labels[:, 2].long() % 4
        direct = model.act.contact.read(rgb).argmax(-1)
        query = feature(rgb[:, :588].reshape(-1, 3, 196), refs["reliability"])
        similarity = query @ refs["grip"][kit].flatten(0, 1).T
        printed = similarity.reshape(-1, 4, 24)[torch.arange(len(rgb)), piece].argmax(1)
        draws = np.full((4, 24, VARIANTS), -1)
        for part, pose in np.ndindex(4, 24):
            ids = np.flatnonzero((piece.numpy() == part) & (answer.numpy() == pose))
            if len(ids):
                draws[part, pose] = rng.choice(ids, size=VARIANTS)
        record = {
            "kit": kit,
            "views": len(labels),
            "unobserved": int((draws[..., 0] < 0).sum()),
        }
        for name, pred in (("k39", direct), ("k56", printed)):
            observed = np.where(draws < 0, -1, pred.numpy()[draws])
            count = bench(policy, observed)
            record[name] = dict(count, read_errors=int((pred != answer).sum()))
        print(record, flush=True)
        report["kits"].append(record)
    report["confirmed_in_model"] = any(item["k39"]["cycle"] for item in report["kits"])
    write(Path("experiments/library/results/k60.json"), report)


if __name__ == "__main__":
    run()
