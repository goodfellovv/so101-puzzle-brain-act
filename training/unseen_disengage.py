"""Fit ACT's revision head and bench-test retraction from physical obstructions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import hard
from evaluate import checksum
from expert.kinematics import has_grasp
from floating_scene import remove_tape
from reference_policy import load
from sim import CUBES, Sim
from training.auto_reference import angles
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_obstruction import start
from training.unseen_stall_check import SEED
from training.unseen_stall_memory import History
from training.unseen_texture import read


class Revision(nn.Module):
    def __init__(self):
        super().__init__()
        self.vote = nn.Sequential(nn.Linear(22, 48), nn.SiLU(), nn.Linear(48, 12))

    def forward(self, previous, candidate, refresh, resistance):
        x = torch.cat([previous, candidate, refresh, resistance], 1)
        return self.vote(x).split([10, 2], 1)


def fit():
    torch.manual_seed(2589416)
    head = Revision()
    out = MODELS / "u98.pt"
    if out.exists():
        raise FileExistsError(out)
    old, next_id, reconsider, blocked = torch.cartesian_prod(
        torch.arange(11), torch.arange(10), torch.arange(2), torch.arange(2)
    ).T
    # Training labels only. The prior withdrawal skill was learned on empty closures.
    abort = blocked.bool() & (old == 1)
    target = torch.where(abort, 8, next_id)
    update = torch.where(abort, 1, reconsider)
    inputs = (
        F.one_hot(old, 11)[:, :10].float(),
        F.one_hot(next_id, 10).float(),
        reconsider[:, None].float(),
        blocked[:, None].float(),
    )
    opt = torch.optim.AdamW(head.parameters(), lr=0.04)
    for i in range(1, 401):
        a, b = head(*inputs)
        loss = F.cross_entropy(a, target) + F.cross_entropy(b, update)
        if i % 10 == 0:
            with torch.no_grad():
                good = (a.argmax(1) == target) & (b.argmax(1) == update)
                print(i, "correct", int(good.sum()), flush=True)
                if good.all():
                    torch.save(head.state_dict(), out)
                    print(checksum(out), flush=True)
                    return head.eval()
        opt.zero_grad()
        loss.backward()
        opt.step()
    raise RuntimeError("Training labels not reproduced")


@torch.inference_mode()
def paired(env, act, history, head, index, reference, alert):
    low, high, q, option, chunk, state, pose = start(env, act, SEED, index, True)
    h = None
    tick = None
    repeats = 0
    ready = False
    for k in range(220):
        target = pose @ chunk
        env.step(
            np.clip(target[0].numpy().astype(float), low, high),
            render=False,
            telemetry=False,
        )
        prev, q = q, angles(env)
        if tick is None:
            np.testing.assert_array_equal(
                reference[k], torch.cat([target, prev, q], 1)[0].numpy()
            )
        follow, refresh, _ = act.servo(state, target, prev, q)
        evidence, h = history(target[:, None], prev[:, None], q[:, None], h)
        blocked = hard(evidence[:, 0])[:, 1:]
        query = torch.cat([q, option.sum(1, True)], 1)
        scores = hard(act.select(query))
        # At the boundary the new skill's first action is outside this pilot.
        candidate = torch.cat(
            [scores[:, :2], scores[:, 2:3], q.new_zeros(1, 5), scores[:, 3:]], 1
        )
        a, b = head(option, candidate, refresh, blocked)
        choice, write = hard(a), hard(b)[:, 1:]
        old = option
        option = (1 - write) * old + write * choice
        state, pose = act.servo.select(follow, write, option)
        if write.item():
            if tick is not None and refresh.item():
                ready = True
                break
            if tick is None:
                tick = k
                assert tick == alert
            else:
                repeats += 1
            zero = q.new_zeros(1, 3)
            latent = act.condition(
                option, old, q, zero, zero, zero[:, :1], zero[:, :2], torch.eye(4)[:1]
            )
            chunk = act.decoder.queries(latent).view(-1, 6)
    point = env.data.site("gripperframe").xpos[2]
    released = not has_grasp(env, env.data.body(CUBES[0]))
    return (
        tick,
        k + 1,
        round(float(point) * 1000, 1),
        repeats,
        bool(ready and released and point > 0.08),
    )


def run():
    prepare()
    head = fit()
    net = History().eval()
    net.load_state_dict(read(MODELS / "u96.pt"))
    act = load(MODELS / "u22.pt").act
    env = Sim(render=False, light_render=True)
    remove_tape(env)
    records = []
    try:
        with np.load(DATA / "u97.npz") as f:
            for i, move, _, jam, _, alarm in f["result"]:
                if not jam:
                    continue
                assert move
                r = paired(env, act, net, head, i, f[f"q{i:02d}_1"], alarm)
                print(i, r, flush=True)
                records.append(r)
    finally:
        env.close()
    assert len(records) == 28
    hits = sum(x[4] for x in records)
    repeats = sum(x[3] for x in records)
    print(
        "exits",
        hits,
        "repeats",
        repeats,
        "passed",
        hits >= 25 and repeats <= 1,
        flush=True,
    )


if __name__ == "__main__":
    run()
