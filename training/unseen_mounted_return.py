"""U240. Evaluate a learned RGB return signal in closed loop on five kits."""

import json
from pathlib import Path

import numpy as np
import torch

from brain_act.neural import EVENTS
from evaluate import SETTLE_TICKS, checksum, write
from neural_trial import run_trial
from reference_policy import load
from sim import Sim
from training.closed_mount import RandomMount
from training.kit_data import prepare
from training.kit_unseen import substitute
from training.trio_sources import TrainingSim
from training.unseen_extension import passed
from training.unseen_five import WEIGHTS, ShiftedKit, cards
from training.unseen_return import measurement
from training.unseen_return_replay import SHA, valid
from training.unseen_start import configure
from training.unseen_texture import read
from training.unseen_visual_return import PATH, ReturnView

SEED = 71849035
FOLDER = Path("outputs/unseen/u240")
KEY = "return-five-kits-v1"
BASE = "08b5a5f637585874724d55ed11b6153dc8c8530a7019da95df92ba663babfed4"


class Probe(ShiftedKit):
    def __init__(self, index):
        super().__init__(SEED, index, ((index + 1) % 5, index % 6))

    def setup(self, env, rig=None, images=None):
        if images is not None:
            substitute(env, 0, self.kit, lambda k, f, side: images[k][:, f])
        return configure(
            env,
            rig or RandomMount(env),
            self.index,
            self.index < 6,
            seed=self.seed,
            slots=self.slots,
        )

    def layout(self, env, seed, index, fruit):
        assert (seed, index, fruit) == (SEED, self.index, None)
        self.setup(env)
        return KEY


def episode(i, policy, images):
    task = Probe(i)
    path = FOLDER / f"{i:02}.npz"
    meta = path.with_suffix(".json")
    if meta.exists():
        row = json.loads(meta.read_text())
        assert row["trace_sha256"] == checksum(path)
        assert row["seed"] == SEED and row["base"] == BASE and row["model"] == SHA
        return row
    env = TrainingSim()
    try:
        mount = task.setup(env, RandomMount(env), images)
        row = run_trial(env, policy, None, path, kit_task=task, ticks=1450)
        row.update(
            seed=SEED,
            index=i,
            key=KEY,
            base=BASE,
            model=SHA,
            mount=mount,
            trace_sha256=checksum(path),
        )
        write(meta, row)
        print(i, task.command, row["decisions"][:3], flush=True)
        return row
    finally:
        env.close()


def check_prefix(env, task, row, log):
    """These 1450-step skill rollouts are deliberately shorter than acceptance."""
    n = 1450
    q, u = log["qpos"], log["action"]
    assert row["key"] == task.layout(env, SEED, task.index, None)
    assert (
        row["index"] == task.index
        and row["command"] == str(log["command"]) == task.command
    )
    assert row["steps"] == len(u) == n and not row["stopped"]
    assert row["audit"] == {"brain": n, "act": n, "cameras": n, "written": n}
    assert int(log["settle"]) == SETTLE_TICKS and len(q) == 1 + n + SETTLE_TICKS
    assert log["sha256"].shape == (n, 2) and log["raw"].shape == u.shape == (n, 6)
    assert np.isfinite(u).all()
    np.testing.assert_array_equal(
        np.clip(
            log["raw"].astype(float), *env.model.actuator_ctrlrange[env._actuators].T
        ),
        u,
    )
    event = log["event"]
    assert len(event) == n and [
        (int(k), EVENTS[event[k]]) for k in np.flatnonzero(event)
    ] == [(k, key) for k, key, _ in row["decisions"]]
    goals = log["goal"]
    assert len(goals) == n
    for j, (start, _, target) in enumerate(row["decisions"]):
        end = row["decisions"][j + 1][0] if j + 1 < len(row["decisions"]) else n
        assert target is not None and (goals[start:end] == target).all()
    np.testing.assert_array_equal(env.data.qpos, q[0])
    for k in range(n + SETTLE_TICKS):
        if k < n:
            env.step(u[k], render=False, telemetry=False)
        else:
            env.advance(telemetry=False)
        assert np.array_equal(q[k + 1], env.data.qpos), k
    assert (log["site"] == row["site"]).all()
    final = task.score(env, np.asarray(row["site"]), q, log, row["decisions"])
    assert all(row[k] == v for k, v in final.items() if k != "success")
    assert not row["success"]


def audit(i, home, row):
    task = Probe(i)
    env = Sim(render=False, light_render=True)
    try:
        with np.load(FOLDER / f"{i:02}.npz") as log:
            check_prefix(env, task, row, log)
            decisions = row["decisions"]
            t = decisions[1][0] if len(decisions) > 1 else None
            first = decisions[0][2]
            q = log["qpos"]
            correct = valid(q, t, home)
            lifted = False
            if first is not None:
                j = int(np.flatnonzero(task.slots == first[0])[0])
                z = q[: (t if t is not None else row["steps"]) + 1, 6 + 7 * j + 2]
                lifted = bool((z.max() - z[0] >= 0.035) and row["correct_queries"])
            print("audit", i, "return", correct, "lift", lifted, flush=True)
            return {"index": i, "at": t, "valid": correct, "lifted": lifted}
    finally:
        env.close()


@torch.inference_mode()
def run():
    prepare()
    assert passed("u238") and passed("u239")
    assert checksum(WEIGHTS) == BASE and checksum(PATH) == SHA
    FOLDER.mkdir(parents=True, exist_ok=True)
    assert not (FOLDER / "summary.json").exists()
    policy = load(WEIGHTS)
    policy.brain.idle = ReturnView().eval()
    policy.brain.idle.load_state_dict(read(PATH))
    images = cards()
    rows = [episode(i, policy, images) for i in range(8)]
    _, home, _ = measurement()
    checks = [audit(i, home, r) for i, r in enumerate(rows)]
    landed = sum(c["lifted"] for c in checks)
    early = sum(c["valid"] is False for c in checks)
    score = [sum(c["valid"] is True for c in g) for g in (checks[:6], checks[6:])]
    ok = landed >= 6 and not early and score[0] >= 5 and score[1] == 2
    write(
        FOLDER / "summary.json",
        {
            "seed": SEED,
            "base": BASE,
            "model": SHA,
            "checks": checks,
            "trials": rows,
            "passed": ok,
        },
    )
    print("valid", score, "early", early, "lifted", landed, "passed", ok, flush=True)


if __name__ == "__main__":
    run()
