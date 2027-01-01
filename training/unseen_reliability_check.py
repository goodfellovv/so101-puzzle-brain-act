"""One fixed validation of U73 on two fresh groups. No fitting."""

import argparse
from pathlib import Path

from training.unseen_terminal_scene import render

ARGS = (Path("outputs/unseen/cells75"), 33590127, 913583, 8, (5, 7, 9))


def check():
    import numpy as np
    import torch

    from evaluate import checksum
    from reference_policy import load
    from training.kit_data import prepare
    from training.trio_cells import references
    from training.trio_reference import prints
    from training.unseen_calibrate import compose
    from training.unseen_grip_data import DATA, MODELS
    from training.unseen_native import NATIVE, layout
    from training.unseen_quadrants import common, decisions
    from training.unseen_terminal import rates
    from training.unseen_terminal_check import observe
    from training.unseen_texture import read

    prepare()
    source = MODELS / "u73.pt"
    assert (
        checksum(source)
        == "4e00a14059b6f0ce9ac289e7c5df94ced09585b04e2d3c4fd82cfce3289a512a"
    )
    brain = load(MODELS / "u22.pt").brain
    group = common("u75", range(8))
    counts = group[-1].sum(-1).bincount()
    assert counts.tolist() == [720, 288, 288, 144]
    ref = references(torch.cat([prints(i) for i in range(3)]))
    rows = []
    with torch.inference_mode():
        for start in range(0, 720, 12):
            views = torch.from_numpy(
                np.load(NATIVE / f"views-{start:04d}.npy", mmap_mode="c")
            )
            samples = [layout(i) for i in range(start, start + 12)]
            sites, states = [
                torch.from_numpy(np.stack(arr))
                for arr in list(zip(*samples, strict=True))[:2]
            ]
            labels = torch.arange(start, start + 12) % 18
            for j in range(0, 12, 2):
                k = slice(j, j + 2)
                x = views[k].float().permute(0, 3, 1, 2) / 255
                features = observe(brain, x, x, sites[k].float(), ref[labels[k]])
                rows.append((features, states[k].flatten()))
            if (start + 12) % 180 == 0:
                print(start + 12, "known", flush=True)
        pair = tuple(torch.cat(t) for t in zip(*rows, strict=True))
        torch.save(pair, DATA / "u75-known.pt")
        print("known", checksum(DATA / "u75-known.pt"), pair[1].bincount(), flush=True)
        before = rates(brain, [pair], True)
        base = decisions(brain, group)
        judge = compose(brain)
        judge.fuse.load_state_dict(read(source))
        brain.board.verify.judge = judge.eval()
        after = rates(brain, [pair], True)
        new = decisions(brain, group)
    print(
        "counts", counts.tolist(), "old", base.tolist(), "new", new.tolist(), flush=True
    )
    print("holdout", before, after, flush=True)
    errors = (new - base) / counts
    external = (
        after[0] - before[0] <= 0.005
        and max(v - u for u, v in zip(before[1], after[1], strict=True)) <= 0.03
        and after[2] == 0
    )
    passed = (
        new.sum() <= 0.75 * base.sum()
        and new[2] * 3 <= base[2] * 2
        and errors[0] <= 0.01
        and errors[1] <= 0.03
        and new[3] == 0
    )
    print(
        "shared view",
        bool(passed),
        "individual",
        bool(external),
        "passed",
        bool(passed and external),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("render", "features", "check"))
    job = p.parse_args().job
    if job == "render":
        render(*ARGS)
    elif job == "features":
        from training.unseen_terminal_data import build

        build(*ARGS, name="u75")
    else:
        check()
