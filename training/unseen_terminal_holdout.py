"""Fresh cohorts and paired evaluation for the frozen U69 verification head."""

import argparse
from pathlib import Path

from training.unseen_terminal_scene import render

VIEWS = Path("outputs/unseen/cells70")
ARGS = (VIEWS, 11479573, 874303, 8, (5, 7, 9))


def compare():
    from evaluate import checksum
    from reference_policy import load
    from training.kit_data import prepare
    from training.unseen_grip_data import DATA, MODELS
    from training.unseen_quadrants import Compare, Relations, common, decisions
    from training.unseen_terminal import rates
    from training.unseen_texture import cache, read

    prepare()
    source = MODELS / "u69.pt"
    assert (
        checksum(source)
        == "04c9bc992a6a2c21fd9185d763c0a1437b2ca7dece7010f695053e0695050eae"
    )
    brain = load(MODELS / "u22.pt").brain
    head = brain.board.verify
    net = Relations()
    net.load_state_dict(read(source))
    group = common("u70", range(8))
    counts = group[-1].sum(-1).bincount()
    assert counts.tolist() == [720, 288, 288, 144]
    check = [cache(head, read(DATA / "u21c-holdout.pt"))]
    before = rates(brain, check, True)
    base = decisions(brain, group)
    head.judge = Compare(head.judge, net).eval()
    after = rates(brain, check, True)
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

        build(*ARGS, name="u70")
    else:
        compare()
