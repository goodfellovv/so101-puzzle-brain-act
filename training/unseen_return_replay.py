"""U239. Diagnostic replay of the first opportunity signal in five saved tasks."""

import mujoco
import numpy as np
import torch

from brain_act.closed import Opportunity, PairedRest
from evaluate import checksum
from training.closed_video import digest
from training.unseen_five import (
    FOLDER,
    ShiftedKit,
    TrainingSim,
    cards,
    get_plan,
    prepare,
    record,
)
from training.unseen_return import base, measurement
from training.unseen_texture import read
from training.unseen_visual_return import PATH, ReturnView

SHA = "2f2465513255db6dc4fbc4ea84954ebaad75492bb704ec632e49bf8eacfedd44"


def first_request(net, head, patches):
    ref = patches[:1]
    obs = torch.cat(
        [
            net(batch, ref.expand_as(batch)).softmax(1)[:, :1]
            for batch in patches[1:].split(32)
        ]
    )
    timeline = torch.cat([obs, torch.ones_like(obs)], 1)
    logits, _ = head(timeline[None], torch.zeros(1, 16))
    selected = logits[0].argmax(1).nonzero().flatten()
    return int(selected[0] + 1) if len(selected) else None


def frames(env, i, limit):
    with np.load(FOLDER / f"{i:02}.npz") as f:
        q, hashes = f["qpos"][: limit + 1], f["sha256"][: limit + 1]
    views = []
    for tick, pos in enumerate(q):
        env.data.qpos[:] = pos
        mujoco.mj_forward(env.model, env.data)
        image = env.frames(["top"])["top"]
        assert digest(image) == hashes[tick, 0]
        views.append(image[1::4, 1:97:4].copy())
    return q, torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).float() / 255


def valid(q, t, home):
    if t is None:
        return None
    d = np.abs(q[: t + 1, :5] - home[:5]).max(1)
    return bool(d.max() > 0.25 and d[-1] <= 0.05)


@torch.inference_mode()
def run():
    prepare()
    assert checksum(PATH) == SHA
    plan = get_plan()
    images = cards()
    _, home, _ = measurement()
    reference = base(PairedRest(), "idle")
    head = base(Opportunity(), "opportunity")
    candidate = ReturnView().eval()
    candidate.load_state_dict(read(PATH))
    improved = lost = early = total = 0
    for i, case in enumerate(plan["cases"]):
        env = TrainingSim()
        try:
            row = record(i, plan)
            task = ShiftedKit(int(plan["seed"]), i, case)
            assert task.setup(env, images=images) == row["mount"]
            actual = row["decisions"][1][0] if len(row["decisions"]) > 1 else None
            limit = actual if actual is not None else 1700
            q, pixels = frames(env, i, limit)
            first, second = [
                first_request(net, head, pixels) for net in [reference, candidate]
            ]
            ok = valid(q, second, home)
            print(
                i,
                "frames",
                len(q),
                "actual",
                actual,
                "replayed",
                first,
                "new",
                second,
                "after return",
                ok,
                flush=True,
            )
            assert actual == first
            total += len(q)
            if actual is None:
                lost += 1
                improved += int(ok is True)
            early += int(ok is False)
        finally:
            env.close()
    print(
        "checked",
        total,
        "recovered",
        improved,
        "of",
        lost,
        "premature",
        early,
        "passed",
        lost == 3 and improved >= 2 and not early,
        flush=True,
    )


if __name__ == "__main__":
    run()
