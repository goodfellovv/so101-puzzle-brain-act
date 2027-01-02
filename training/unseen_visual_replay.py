"""U255. Offline wrist readout audit, without fitting to evaluation episodes."""

import gc
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from brain_act.corrective_policy import SquareEvidence
from evaluate import checksum
from reference_policy import build
from reference_scene import ReferenceSim
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.unseen_almost_done import KEYS, near
from training.unseen_corrective_act import WEIGHTS
from training.unseen_grip_data import MODELS
from training.unseen_texture import read
from unseen_setup import install
from verify_neural import digest

SAVE = Path("outputs/unseen/u255")


def wrist(env, q, sha, t):
    env.data.qpos[:] = q[t]
    mujoco.mj_forward(env.model, env.data)
    rgb = env.frames(["wrist"])["wrist"]
    assert digest(rgb) == sha[t, 1], (t, digest(rgb), sha[t, 1])
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255


def episode(env, rig, base, visual, row, trace):
    assert checksum(trace) == row["trace_sha256"]
    env.bind(np.array([c["identity"] for c in row["cards"]]))
    env.reset("scatter_0")
    rig.vary(int(row["seed"]), row["index"])
    with np.load(trace) as z:
        q, sha = z["qpos"], z["sha256"]
        kit = int(z["collection"].argmax())
    a = base.act
    initial = wrist(env, q, sha, 0)
    grid, colour, _ = a.adapt.grid(initial, a.adapt.initial())
    here = torch.tensor([row["site"]], dtype=torch.float32)
    rows = []
    for t, _, goal in row["decisions"]:
        if goal is None:
            continue
        if t + 54 >= len(sha):
            rows.append([t, None, None])
            continue
        c, face, _, _ = goal
        target = base.brain.board.prototype[:, 6 * kit + face][None]
        pair = torch.stack(
            [a.adapt.sample(wrist(env, q, sha, t + j), grid, colour) for j in (27, 54)],
            1,
        )
        out = visual(a.attention.fuse(pair), here, target, torch.eye(4)[c : c + 1])
        request = int(out.argmax(1))
        expected = int(near(q[t], row) == c)
        rows.append([t, expected, request])
    return rows


def audit(k, package, visual):
    save = SAVE / f"u{k}.json"
    if save.exists():
        return json.loads(save.read_text())
    source = Path(f"experiments/unseen/u{k}")
    plan = json.loads((source / "plan.json").read_text())
    rows = json.loads((source / "results.json").read_text())["trials"]
    assert (
        json.loads((source / "verified.json").read_text())["replayed"]
        == len(rows)
        == 10
    )
    (folder,) = Path(f"outputs/unseen/u{k}").glob("acceptance-*")
    kit = tuple(map(Path, plan["kit"]))
    assert all(checksum(f) == plan["frozen"][str(f)] for f in kit)
    base = build(install(package, *kit))
    env = ReferenceSim(*kit, public=True)
    records = []
    try:
        rig = RandomMount(env)
        for i, row in enumerate(rows):
            assert row["index"] == i
            records.append(episode(env, rig, base, visual, row, folder / f"{i:02}.npz"))
    finally:
        env.close()
    temp = save.with_suffix(".tmp")
    temp.write_text(json.dumps(records))
    temp.rename(save)
    return records


@torch.inference_mode()
def main():
    prepare()
    SAVE.mkdir(parents=True, exist_ok=True)
    for name in ("u205-package", "u247"):
        assert checksum(MODELS / f"{name}.pt") == WEIGHTS[name]
    package = read(MODELS / "u205-package.pt")
    visual = SquareEvidence().eval()
    visual.load_state_dict(read(MODELS / "u247.pt"))
    total = np.zeros(5, dtype=int)
    for k in (*KEYS, 196):
        records = audit(k, package, visual)
        gc.collect()
        counts = np.zeros_like(total)
        for i, attempts in enumerate(records):
            for t, expected, predicted in attempts:
                if expected is None:
                    counts[-1] += 1
                    continue
                counts[2 * expected + predicted] += 1
                if expected or predicted:
                    print("observation", k, i, t, expected, predicted, flush=True)
        total += counts
        print("series", k, counts, flush=True)
    tn, fp, fn, tp, _skipped = total
    print(
        "tn fp fn tp skipped",
        total,
        "hashes",
        120 + 2 * sum(total[:4]),
        "passed",
        bool(tp + fn and tp >= 0.7 * (tp + fn) and fp <= 0.01 * (tn + fp)),
        flush=True,
    )


if __name__ == "__main__":
    main()
