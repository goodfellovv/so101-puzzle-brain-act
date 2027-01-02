"""U309. Compare two image heads at identical decision frames. No optimizer or actions."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from brain_act.neural import text_input
from evaluate import checksum
from sim import CELL_CENTERS, POSITION_TOLERANCE, YAW_TOLERANCE
from task import face_yaw, upright, yaw_error
from training.unseen_almost_done import KEYS
from training.unseen_context_cost import WEIGHT
from training.unseen_context_stop import SquareContext, brain_only
from training.unseen_terminal_check import observe
from training.unseen_texture import read

SERIES = (*KEYS, 196, 223, 225)
DEST = Path("outputs/unseen/u309")


def complete(q, row):
    coords = q[6:].reshape(4, 7)
    cube = SimpleNamespace(xmat=np.empty(9))
    centers = row["site"] + np.asarray(CELL_CENTERS)
    face = row["label"] % 6
    for card in row["cards"]:
        single = coords[card["body"]]
        mujoco.mju_quat2Mat(cube.xmat, single[3:])
        if (
            np.linalg.norm(single[:2] - centers[card["part"]]) > POSITION_TOLERANCE
            or abs(single[2] - 0.02) > 0.001
            or not upright(cube, face)
            or yaw_error(face_yaw(cube, face), 0) > YAW_TOLERANCE
        ):
            return False
    return True


def image(frames, hashes, tick):
    rgb = frames[f"top{tick}"]
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == hashes[tick]
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255


def materials(k):
    (folder,) = Path(f"outputs/unseen/u{k}").glob("acceptance-*")
    plan = json.loads((folder / "plan.json").read_text())
    source = next(Path(p) for p in plan["frozen"] if p.endswith(".pt"))
    assert checksum(source) == plan["frozen"][str(source)]
    refs = read(source)["prototypes"].clone()
    results = json.loads((folder / "results.json").read_text())
    assert results["complete"] and len(results["trials"]) == 10
    return folder, refs, results["trials"]


@torch.inference_mode()
def extract():
    DEST.mkdir(exist_ok=True, parents=True)
    b = brain_only()
    for k in SERIES:
        folder, refs, rows = materials(k)
        path = DEST / f"u{k}.pt"
        if path.exists():
            continue
        sequences = []
        checked = 0
        for i, row in enumerate(rows):
            source = folder / f"{i:02}.npz"
            assert checksum(source) == row["trace_sha256"]
            with np.load(source) as frames:
                hashes = frames["sha256"][:, 0]
                latent = frames["latent"]
                q = frames["qpos"]
                first = image(frames, hashes, 0)
                proto = refs[:, row["label"]][None]
                site = torch.tensor(row["site"])[None]
                inventory = torch.from_numpy(frames["inventory"])[:4].float()
                preference = torch.eye(4)[row["decisions"][0][2][0]]
                if k in (223, 225):
                    _, _, state, _ = b(text_input(row["command"]), first, b.initial())
                    preference = state[5][0, 2:6]
                    torch.testing.assert_close(state[5][:, :2], site, atol=0, rtol=0)
                    torch.testing.assert_close(
                        state[5][0, 6:10], inventory, atol=0, rtol=0
                    )
                prev = torch.zeros(4)
                records = []
                for t, _, g in row["decisions"]:
                    rgb = first if t == 0 else image(frames, hashes, t)
                    features = observe(b, first, rgb, site, proto)
                    if k in (223, 225) and t < len(latent):
                        values = (
                            b.board.verify.classify(features)
                            .sigmoid()
                            .flatten()
                            .numpy()
                        )
                        np.testing.assert_allclose(
                            values, latent[t, 1:], rtol=0.0, atol=2e-6
                        )
                        checked += 1
                    records.append(
                        (
                            t,
                            features,
                            prev,
                            preference if t == 0 else torch.zeros(4),
                            complete(q[t], row),
                            g[0] if g is not None else 4,
                        )
                    )
                    if g is not None:
                        prev = torch.eye(4)[g[0]]
                sequences.append((inventory, records))
        tmp = path.with_suffix(".tmp")
        torch.save(sequences, tmp)
        tmp.rename(path)
        print(
            k,
            "decisions",
            sum(len(entries) for _, entries in sequences),
            "checked",
            checked,
            checksum(path),
            flush=True,
        )


def rollout(b, sequence, vision):
    inv, entries = sequence
    x = torch.cat([e[1] for e in entries])
    logits = b.board.verify.judge(x)
    if vision is not None:
        logits = vision(x.unflatten(0, (-1, 4)), logits.unflatten(0, (-1, 4))).flatten(
            0, 1
        )
    confidence = logits.mean(1).reshape(-1, 4).sigmoid()
    previous, first = [torch.stack([t[i] for t in entries]) for i in (2, 3)]
    input = torch.stack([confidence, previous, first, inv.expand_as(previous)], -1)
    choice = b.outcome(input[None], torch.zeros(1, 4, 12))[0][0].argmax(1)
    return choice.tolist()


@torch.inference_mode()
def compare(model=None):
    b = brain_only()
    vision = None
    if model is not None:
        vision = SquareContext().eval()
        vision.load_state_dict(read(model))
        print("model", model, checksum(model))
    total = np.zeros(8, int)
    for k in SERIES:
        stats = np.zeros_like(total)
        for i, seq in enumerate(read(DEST / f"u{k}.pt")):
            old = rollout(b, seq, None)
            new = rollout(b, seq, vision)
            for prior, after, (t, _, _, _, good, expected) in zip(
                old, new, seq[1], strict=True
            ):
                if k in (223, 225):
                    assert prior == expected, (k, i, t, prior, expected)
                correct = good == (prior == 4)
                now = good == (after == 4)
                if now != correct:
                    print(
                        "change",
                        k,
                        i,
                        t,
                        "correct square",
                        good,
                        "prior",
                        prior,
                        "new",
                        after,
                        flush=True,
                    )
                stats += [
                    1,
                    good,
                    good and prior != 4,
                    not good and prior == 4,
                    good and after != 4,
                    not good and after == 4,
                    correct and not now,
                    good and not correct and now,
                ]
        print(k, stats.tolist(), flush=True)
        total += stats
    print(
        "issued, ready, original repeat/early, proposed repeat/early, damaged, recovered",
        total.tolist(),
        flush=True,
    )
    if model is not None:
        print("passed", bool(not total[6] and total[7] >= 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["extract", "baseline", "compare"])
    args = p.parse_args()
    if args.task == "extract":
        extract()
    else:
        compare(WEIGHT if args.task == "compare" else None)
