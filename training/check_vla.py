"""Non-acceptance tests. Interventions and access to physical labels stay here."""

import argparse

import mujoco
import numpy as np
import torch

from brain_act.hand import hand_pixels
from brain_act.vla import load
from evaluate import SETTLE_TICKS, final_score, schedule
from sim import CUBES, Sim
from task import COMMANDS, layout
from training.progress import observe
from training.rollin import diagnostics, step
from training.train_brain import Z, token

CASES = [
    ("drop", "груша", "Хочу только левый верхний угол груши.", [0]),
    ("empty", "банан", "Поставь лишь правый верхний кубик банана", [1]),
    ("twist", "яблоко", "Сложи только нижний ряд яблока", [2, 3]),
    (
        "priority",
        "виноград",
        "Сложи виноград, начни с правого нижнего угла",
        [3, 0, 1, 2],
    ),
]


def twist(s, cell):
    joint = s.data.joint(CUBES[cell] + "_free")
    mat = s.data.body(CUBES[cell]).xmat.reshape(3, 3)
    r = diagnostics(s, cell)[2]
    mujoco.mju_mat2Quat(joint.qpos[3:], (mat @ r.T @ Z @ r).ravel())
    mujoco.mj_forward(s.model, s.data)


@torch.inference_mode()
def trial(actor, s, seed, i, fruit, command, order, fault):
    key = layout(s, seed, i, fruit)
    actor.reset()
    ticks = 0
    picks = []
    events = []
    done = False
    skill = None
    n = 0
    counterfactual = None
    reread = False
    print(i, key, command, fault)
    while ticks < 5000 and n < 150:
        if fault == "twist" and not done and skill == "turn" and not actor.pending:
            before = observe(s, command)
            k = actor.orientation(hand_pixels(before.wrist)[None]).argmax(1)
            nominal = actor.reason.holding(
                actor.intent[0], k, actor.cell, actor.previous, actor.filled
            )
            counterfactual = int(k), nominal
            twist(s, actor.cell)
            print("perturbation, originally", int(k), nominal)
            done = True
        ob = observe(s, command)
        chunk = actor(ob)
        n += 1
        decision = actor.decision[0]
        if decision != "continue":
            events.append(decision)
            print(
                n,
                actor.intent.tolist(),
                actor.decision,
                actor.board_view if decision in ("pick", "stop", "reject") else "",
            )
            if decision in ("turn", "place"):
                label = token(diagnostics(s, actor.cell)[2].astype(int))
                print("read/true", int(actor.view), label)
                if counterfactual is not None:
                    k0, mode0 = counterfactual
                    reread = int(actor.view) == label and label != k0
                    mode = actor.decision[-1] + (3 if decision == "place" else 0)
                    print(
                        "new orientation observed",
                        reread,
                        "old/new action",
                        mode0,
                        mode,
                    )
                    counterfactual = None
            if decision != "repeat":
                skill = decision
            if decision == "pick":
                picks.append(actor.cell)
        if chunk is None:
            break
        if fault == "drop" and not done and n == 2:
            done = True
            continue
        if fault == "empty" and skill == "pick" and len(picks) == 1:
            chunk[:, 5] = np.maximum(chunk[:, 5], 0.49)
            done = True
        chunk = chunk[: 5000 - ticks]
        step(s, chunk)
        ticks += len(chunk)
    step(s, np.tile(s.data.ctrl[s._actuators], (SETTLE_TICKS, 1)))
    result = final_score(s, fruit)
    print(
        "position mm / yaw deg / support",
        [
            (
                round(c["center_error_mm"], 3),
                round(c["yaw_error_deg"], 2),
                c["supported"],
            )
            for c in result["cells"]
        ],
    )
    cells = [j for j, c in enumerate(result["cells"]) if c["success"]]
    valid = (
        cells == sorted(order)
        and bool(picks)
        and picks[0] == order[0]
        and result["withdrawn"]
        and decision == "stop"
    )
    if fault == "drop":
        valid &= events.count("repeat") == 1
    if fault == "empty":
        valid &= "recover" in events and len(picks) == 2
    if fault == "twist":
        valid &= reread
    if fault:
        valid &= done or fault == "priority"
    print(
        "result",
        i,
        fruit,
        "correct",
        valid,
        "ticks",
        ticks,
        "observations",
        n,
        "picks",
        picks,
        "cells",
        cells,
        "full",
        result["success"],
    )
    return valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--dev", type=int, default=3)
    parser.add_argument("--cases", nargs="*", default=[c[0] for c in CASES])
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    actor = load("checkpoints/" + args.name + ".pt")
    s = Sim(light_render=not args.full)
    try:
        seed, fruits = schedule(True)
        for i, fruit in enumerate(fruits[: args.dev]):
            trial(actor, s, seed, i, fruit, COMMANDS[fruit], [0, 1, 2, 3], None)
        for i, (fault, fruit, cmd, order) in enumerate(CASES):
            if fault in args.cases:
                trial(actor, s, 91212, i, fruit, cmd, order, fault)
    finally:
        s.close()


if __name__ == "__main__":
    main()
