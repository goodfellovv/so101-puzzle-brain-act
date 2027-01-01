"""One fixed readout on complete and nearly complete boards from U67."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.trio_cells import references
from training.trio_sources import printed
from training.unseen_grip_data import DATA, MODELS
from training.unseen_terminal_scene import DATA as VIEWS
from training.unseen_terminal_scene import PRINT, N, scene
from training.unseen_texture import read

FROZEN = "c2102cd27ee99efaaf14332a6118c7078ef8857d5d6dc1265423880ab7f51059"


def load_head():
    head = nn.Sequential(
        nn.Sequential(nn.Linear(151, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU()),
        nn.Linear(48, 1),
    )
    path = MODELS / "u66.pt"
    assert checksum(path) == FROZEN
    state = read(path)
    head.load_state_dict(state["model"])
    return head, state


def evidence(x, verifier, branch):
    head, state = branch
    old = verifier.judge(x)
    new = head((x - state["mu"]) / state["sigma"])
    return torch.stack([old, 0.5 * (old + new)], 1).mean(2).sigmoid()


def observe(brain, before, after, site, ref):
    grid, white, _ = brain.adapt.grid(
        before, brain.adapt.initial().expand(len(before), -1)
    )
    window = brain.board.window(site).unflatten(1, (96, 24, 2))
    points = F.grid_sample(grid.permute(0, 3, 1, 2), window, align_corners=False)
    cells = (
        brain.adapt.sample(after, points.permute(0, 2, 3, 1), white)
        .unflatten(2, (4, 24))
        .transpose(1, 2)
    )
    a, b = [v.flatten(0, 1) for v in (cells, ref)]
    return brain.board.verify.features(torch.cat([a, b, 4 * (a - b)], 1))


def choose(brain, matches, order):
    prev = F.pad(F.one_hot(order, 4).float(), (0, 0, 1, 0))
    pref = F.pad(prev[:, 1:2], (0, 0, 0, 4))
    signals = matches[:, None] * prev.cumsum(1)
    sequence = torch.stack([signals, prev, pref, torch.ones_like(prev)], -1)
    result = brain.outcome(sequence, torch.zeros(len(matches), 4, 12))[0]
    return result[:, -1].argmax(1)


@torch.inference_mode()
def run():
    prepare()
    dest = DATA / "u67.npy"
    if dest.exists():
        raise FileExistsError(dest)
    brain = load(MODELS / "u22.pt").brain
    student = load_head()
    groups = []
    for group in range(8):
        refs = references(printed(PRINT + group))
        for start in range(180 * group, 180 * (group + 1), 12):
            images = torch.from_numpy(
                np.load(VIEWS / f"views-{start:04d}.npy", mmap_mode="c")
            )
            samples = [scene(i) for i in range(start, start + 12)]
            site, face, label, order = [
                torch.from_numpy(np.stack(rows))
                for rows in list(zip(*samples, strict=True))[:4]
            ]
            for j in range(0, len(images), 2):
                k = slice(j, j + 2)
                a, b = (images[k].float().permute(0, 1, 4, 2, 3) / 255).unbind(1)
                x = observe(brain, a, b, site[k].float(), refs[face[k]])
                logits = evidence(x, brain.board.verify, student).view(len(a), 4, 2)
                old, new = [
                    choose(brain, branch, order[k]) for branch in logits.unbind(2)
                ]
                groups.append(torch.stack([label[k], old, new], 1))
        print("checked", len(groups) * 2, flush=True)
    outcomes = torch.cat(groups).numpy()
    assert len(outcomes) == N
    np.save(dest, outcomes)
    category = outcomes[:, 0]
    sizes = np.bincount(category)
    np.testing.assert_array_equal(sizes, [720, 288, 288, 144])
    errors = (outcomes[:, 1:] == 4) != (category[:, None] == 0)
    by_type = np.stack([errors[category == i].sum(0) for i in range(4)])
    print("counts", sizes, "missed STOP, false STOP x3", by_type.tolist(), flush=True)
    diff = by_type[:, 1] - by_type[:, 0]
    passed = (
        diff.sum() < 0
        and diff[0] <= 0
        and max(diff[1:] / sizes[1:]) <= 0.03
        and by_type[-1, 1] == 0
    )
    print("total errors", errors.sum(0), "passed", bool(passed), flush=True)


if __name__ == "__main__":
    run()
