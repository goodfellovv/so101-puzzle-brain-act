"""Generate full, replayable, checked demonstrations on CPU."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from sim import Sim
from task import COMMANDS, GOALS, Goal, layout, score
from teacher.expert import AssemblyExpert, ExpertFailure, get_state, set_state


def motor_labels(expert, offset):
    """Half-open teacher segments. A tilt includes the following regrasp."""
    goal = expert.goal
    bounds = [0, *expert.staging_steps, len(expert.commands)]
    if not expert.staging_steps or len(expert.staging_steps) != len(expert.turns) + 1:
        raise ValueError("Missing staging event")
    if any(right <= left for left, right in zip(bounds, bounds[1:])):
        raise ValueError("Inconsistent skill boundaries")
    stages = [("pick", None), *(("turn_90", t["face"]) for t in expert.turns), ("place", None)]
    return [
        {
            "start": offset + start,
            "stop": offset + end,
            "skill": name,
            "cube": goal.cube,
            "target_face": goal.face,
            "turn_to": face,
            "cell": goal.cell,
            "yaw": goal.yaw,
        }
        for (name, face), start, end in zip(stages, bounds[:-1], bounds[1:], strict=True)
    ]


def generate(sim, seed, index, out, *, nominal=False, corrections=None, terminal=0, paired=False):
    fruit = list(COMMANDS)[index % len(COMMANDS)]
    layout_index = index // len(COMMANDS) if paired else index
    key = layout(sim, seed, layout_index, fruit)
    learner = {}
    history = []
    if corrections is not None:
        with np.load(corrections / f"{seed}-{index}.npz", allow_pickle=False) as record:
            if int(record["seed"]) != seed or int(record["index"]) != index:
                raise ValueError("Roll-in identity mismatch")
            # Verify physical reachability before using a non-nominal start.
            for control in record["rollin"]:
                history.append(sim.data.qpos[sim._joint_qpos].copy())
                sim.step(control, render=False)
            if not np.array_equal(get_state(sim), record["state"]):
                raise ValueError("Failed to reproduce learner state")
            learner = dict(policy=str(record["sha256"]), learner_ticks=len(record["rollin"]))
    initial = get_state(sim)
    completed = []
    actions, turns, labels = [], [], []
    rng = np.random.default_rng([seed, index, 100])
    disturb_cell = int(rng.integers(4))
    mode = ("miss", "drop")[index % 2] if not nominal and index % 5 in (0, 1) else ""
    recovery = {}
    for cell, target in enumerate(GOALS[fruit]):
        goal = Goal(*target, cell)
        shift = 0.0 if nominal else float(rng.uniform(-0.002, 0.002))
        expert = AssemblyExpert(sim, goal, completed, shift)
        try:
            if mode and cell == disturb_cell:
                start = get_state(sim)
                plan = expert.run()
                set_state(sim, start)
                perturb = AssemblyExpert(sim, goal, completed)
                prefix, distance = perturb.disturbance(plan, mode, rng.choice([-1, 1]))
                recovery = dict(mode=mode, cell=cell, shift_mm=round(distance * 1e3, 3))
                start_tick = sum(map(len, actions))
                labels.append(
                    {
                        "skill": "ignore",
                        "cause": mode,
                        "start": start_tick,
                        "stop": start_tick + len(prefix),
                    }
                )
                actions.append(prefix)
                expert = AssemblyExpert(sim, goal, completed, shift)
            solved = expert.run()
            labels.extend(motor_labels(expert, sum(map(len, actions))))
            actions.append(solved)
        except ExpertFailure as exc:
            raise ExpertFailure(f"{cell} {str(exc)[:240]}") from exc
        turns.append(len(expert.turns))
        completed.append(goal)
    if not sim._is_success():
        raise ExpertFailure("unstable placement")
    stop_tick = sum(map(len, actions))
    if terminal:
        actions.append(np.repeat(actions[-1][-1:], terminal, axis=0))
    actions = np.concatenate(actions)
    set_state(sim, initial)
    states = []
    for command in actions:
        states.append(sim.data.qpos.copy())
        sim.step(command, render=False)
    if not sim._is_success() or not all(score(sim, g)["success"] for g in completed):
        raise ExpertFailure("replay failed")
    path = out / f"{seed}-{index}.npz"
    with path.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(
            file,
            initial=initial,
            qpos=states,
            action=actions,
            command=COMMANDS[fruit],
            key=key,
            labels_json=json.dumps(labels),
            stop_tick=stop_tick,
            turns=turns,
            recovery=mode,
            **({"past_joints": np.asarray(history, dtype=np.float32)} if history else {}),
        )
    path.with_suffix(".tmp").replace(path)
    return dict(
        steps=len(actions), fruit=fruit, turns=turns, recovery=recovery, terminal=terminal, **learner
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/train"))
    parser.add_argument("--seed", type=int, default=70501)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument(
        "--nominal", action="store_true", help="No additional disturbances or hover jitter"
    )
    parser.add_argument("--corrections", type=Path, help="Physics roll-ins for training only")
    parser.add_argument(
        "--paired", action="store_true", help="Attempt all six commands per initial layout"
    )
    parser.add_argument(
        "--terminal", type=int, default=0, help="Additional ticks holding the final command"
    )
    args = parser.parse_args()
    if args.terminal < 0:
        parser.error("Negative terminal length")
    if args.paired and args.corrections:
        parser.error("Roll-ins have their own distinct layout identifiers")
    if not 0 <= args.seed < (1 << 62):
        parser.error("Training seeds are restricted to [0, 2**62)")
    args.out.mkdir(exist_ok=True, parents=True)
    sim = Sim(render=False)
    try:
        for i in range(args.start, args.start + args.attempts):
            if (args.out / f"{args.seed}-{i}.npz").exists():
                continue
            t = time.monotonic()
            try:
                row = generate(
                    sim,
                    args.seed,
                    i,
                    args.out,
                    nominal=args.nominal,
                    corrections=args.corrections,
                    terminal=args.terminal,
                    paired=args.paired,
                )
            except (ExpertFailure, RuntimeError) as exc:
                row = dict(rejected=str(exc))
            row.update(
                seed=args.seed, index=i, nominal=args.nominal, seconds=round(time.monotonic() - t, 3)
            )
            if args.paired:
                row.update(
                    layout_index=i // len(COMMANDS), command=list(COMMANDS.values())[i % len(COMMANDS)]
                )
            with (args.out / "generation.jsonl").open("a") as f:
                print(json.dumps(row, ensure_ascii=False), file=f)
            print(row, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    main()
