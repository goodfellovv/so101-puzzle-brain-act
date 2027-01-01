"""Audit an immutable neural-v1 run using the original high-detail physics model."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from evaluate import (
    ACCEPTANCE_TICKS,
    NEURAL_FACTORIES,
    SETTLE_TICKS,
    apply_conditions,
    checksum,
    distribution_spec,
    final_score,
    lighting_plan,
    neural_loader,
)
from sim import SCENE_PATH, Sim
from task import COMMANDS


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def traced_tick(tick, sim, net, *args):
    """Observe a replay. Record project calls, neural layers and actuator I/O."""
    names = {id(m): k for k, m in net.named_modules()}
    calls = []

    def profile(frame, event, fn):
        module = frame.f_globals.get("__name__", "")
        if (
            event == "c_call"
            and module in {"sim", "neural_trial"}
            and fn.__name__ in {"mj_step", "mj_forward", "from_numpy", "tensor"}
        ):
            calls.append(fn.__name__)
        if event != "call":
            return
        code = frame.f_code
        key = code.co_name
        if module in {
            "sim",
            "neural_trial",
            "brain_act.neural",
            "brain_act.adapted",
            "brain_act.floating",
            "brain_act.closed",
            "brain_act.autonomous",
            "brain_act.kit",
            "grip_fusion",
            "reference_policy",
            "brain_act.catalogue",
            "brain_act.placement",
            "brain_act.unseen",
            "pixel_render",
        } and not key.startswith("<"):
            calls.append(f"{module}.{code.co_qualname}")
        elif module.startswith("torch.nn.") and key == "forward":
            layer = names.get(id(frame.f_locals.get("self")))
            if layer:
                calls.append(f"{layer} ({code.co_qualname})")
        elif module.startswith("mujoco.") and key in {"update_scene", "render"}:
            calls.append(code.co_qualname)
        elif module.startswith("numpy.") and key == "clip":
            calls.append("numpy.clip")

    old = sys.getprofile()
    sys.setprofile(profile)
    try:
        record = tick(sim, net, *args)
    finally:
        sys.setprofile(old)
    require("sim.Sim._is_success" not in calls, "on-tick score computation")
    require(
        sum(
            calls.count(n)
            for n in (
                "brain_act.neural.NeuralACT.forward",
                "brain_act.floating.FreeACT.forward",
                "brain_act.closed.SensorACT.forward",
            )
        )
        == 1,
        "ACT calls",
    )
    require(
        sum(
            calls.count(n)
            for n in (
                "brain_act.neural.Brain.forward",
                "brain_act.floating.FreeBrain.forward",
                "brain_act.closed.AssemblyBrain.forward",
                "brain_act.closed.VisualBrain.forward",
                "brain_act.kit.KitBrain.forward",
            )
        )
        == 1,
        "Brain calls",
    )
    return record, calls


def repredict(folder, plan, weights, ticks, episode=0):
    """Repeat the real loop and substitute a prior RGB frame in a separate call."""
    import torch

    from brain_act.neural import EVENTS, initial, text_input
    from neural_trial import control_tick
    from pixel_layout import layout
    from pixel_render import PixelSim

    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    if plan["distribution"].startswith(("unseen-", "reference-")):
        from library_series import protocol
        from library_trial import arrange
        from reference_policy import load

        spec = protocol(plan, weights)
        require(checksum(weights) == spec.digest, "checkpoint mismatch")
        net = load(weights)
        sim = spec.environment()
        task, _, _ = arrange(sim, spec.seed, episode, *spec.trials[episode])
        instruction = spec.labels[plan["cases"][episode][0]]
    elif plan["distribution"].startswith("library-"):
        from brain_act.kit import load
        from library_scene import LibrarySim, configure_foreign
        from library_series import TRIO_DISTRIBUTIONS
        from library_trial import arrange
        from trio_scene import TrioSim

        net = load(weights)
        sim = TrioSim() if plan["distribution"] in TRIO_DISTRIBUTIONS else LibrarySim()
        if plan["distribution"] == "library-open-v1":
            configure_foreign(
                sim, int(plan["seed"]), episode, plan["cases"][episode][0]
            )
        task, _, _ = arrange(sim, int(plan["seed"]), episode, *plan["cases"][episode])
        instruction = task.command
    else:
        net = neural_loader(plan)(weights)
        fruit = plan["fruits"][episode]
        sim = PixelSim()
        layout(sim, int(plan["seed"]), episode, fruit)
        apply_conditions(sim, plan, episode)
        instruction = COMMANDS[fruit]
    state = getattr(net, "initial", initial)()
    bounds = sim.model.actuator_ctrlrange[sim._actuators].T
    samples = []
    closed = hasattr(getattr(net.act, "core", net.act), "servo")
    alternative = None
    effects = []
    try:
        with np.load(folder / f"{episode:02d}.npz") as log, torch.inference_mode():
            command = text_input(instruction)
            hashes = log["sha256"]
            raw, actions, targets, events = [
                log[k] for k in ("raw", "action", "goal", "event")
            ]
            count = min(ticks, len(events))
            for i in range(count):
                old = state
                if i == 270 or (i == 54 and closed):
                    (state, record), calls = traced_tick(
                        control_tick, sim, net, command, state, bounds
                    )
                else:
                    state, record = control_tick(sim, net, command, state, bounds)
                top, wrist, q, event, goal, u, action = record
                require(int(event) == events[i], f"event {i}")
                require(
                    [digest(v.numpy()) for v in (top, wrist)] == hashes[i].tolist(),
                    f"input {i}",
                )
                np.testing.assert_array_equal(raw[i], u[0].numpy())
                if goal.shape[-1] >= 24:
                    np.testing.assert_array_equal(
                        log["site"][i], goal[0, 22:24].numpy()
                    )
                if i == len(actions):
                    require(EVENTS[events[i]] == "stop", "missing stop")
                    break
                np.testing.assert_array_equal(action, actions[i])
                np.testing.assert_array_equal(
                    targets[i],
                    [int(s.argmax()) for s in goal[:, :22].split([4, 6, 4, 8], -1)],
                )
                if i == 0:
                    first = wrist
                if alternative is not None and 54 < i <= 84:
                    # Audit only. A single substituted frame, then the original
                    # readings and frames. No counterfactual action reaches MuJoCo.
                    other_step = net(command, top, wrist, q, alternative)
                    alternative = other_step[3]
                    require(torch.equal(other_step[1], goal), "changed goal in audit")
                    effects.append([i, float((other_step[2] - u).abs().max())])
                if i in (0, 40, 80, 120, 225, 270, 340, 500) or (i == 54 and closed):
                    intervention = net(command, top, first, q, old)
                    require(torch.equal(intervention[1], goal), "wrist changed brain")
                    if closed and i == 54:
                        alternative = intervention[3]
                    other = intervention[2][0].numpy()
                    samples.append(
                        {
                            "tick": i,
                            "command": instruction,
                            "event": EVENTS[event.item()],
                            "goal": targets[i].tolist(),
                            **(
                                {"site": goal[0, 22:24].tolist()}
                                if goal.shape[-1] >= 24
                                else {}
                            ),
                            "top_sha256": hashes[i, 0],
                            "wrist_sha256": hashes[i, 1],
                            "q": q[0].tolist(),
                            "network": u[0].tolist(),
                            "sent": action.tolist(),
                            "swap_wrist_with_tick_0": other.tolist(),
                            "max_difference_rad": float(np.abs(other - raw[i]).max()),
                            **({"calls": calls} if i in (54, 270) else {}),
                        }
                    )
        details = {"wrist_54_follow_up": effects} if effects else {}
        return {
            "episode": episode,
            "predictions": count,
            "examples": samples,
            **details,
        }
    finally:
        sim.close()


def replay(sim, layout, seed, fruit, index, row, log, *, kit_task=None):
    key = layout(sim, seed, index, fruit)
    q = log["qpos"]
    act = log["action"]
    n = len(act)
    require(row["index"] == index and row["key"] == key, "episode mismatch")
    command = COMMANDS[fruit] if kit_task is None else kit_task.command
    require(str(log["command"]) == row["command"] == command, "command mismatch")
    require(
        n == row["steps"] <= ACCEPTANCE_TICKS and n == len(log["goal"]),
        "length",
    )
    m = n + int(row["stopped"])
    require(
        row["audit"] == {"brain": m, "act": m, "cameras": m, "written": n}, "call count"
    )
    require(
        log["sha256"].shape == (m, 2) and log["raw"].shape == (m, 6),
        "missing predictions",
    )
    raw = log["raw"][:n].astype(float)
    require(row["clipped_ticks"] == int(np.any(act != raw, axis=1).sum()), "clipping")
    np.testing.assert_array_equal(
        np.clip(raw, *sim.model.actuator_ctrlrange[sim._actuators].T), act
    )
    event = log["event"]
    require(len(event) == m and (event[:n] < 5).all(), "event length or stop")
    if row["stopped"]:
        require(event[-1] == 5, "missing stop")
    names = ["continue", "advance", "retry", "skip", "start", "stop"]
    require(
        [(int(i), names[event[i]]) for i in np.flatnonzero(event)]
        == [(i, e) for i, e, _ in row["decisions"]],
        "decisions",
    )
    require(n == ACCEPTANCE_TICKS or row["stopped"], "early termination")
    require(
        int(log["settle"]) == SETTLE_TICKS and len(q) == n + 1 + SETTLE_TICKS,
        "settling",
    )
    require(
        len(act.shape) == 2 and act.shape[1] == 6 and np.isfinite(act).all(),
        "action shape",
    )
    goal = log["goal"]
    prev = None
    for j, (start, event, target) in enumerate(row["decisions"]):
        next_start = row["decisions"][j + 1][0] if j + 1 < len(row["decisions"]) else n
        if event == "stop":
            require(start == n and row["stopped"], "invalid stop")
        else:
            require((goal[start:next_start] == target).all(), "mutating target")
            if event == "retry":
                require(prev == target, "retry changed goal")
            if event == "skip":
                require(prev[0] != target[0], "skip reused cube")
            prev = target
    np.testing.assert_array_equal(q[0], sim.data.qpos)
    for k in range(n + SETTLE_TICKS):
        if k < n:
            sim.step(act[k], render=False, telemetry=False)
        else:
            sim.advance(telemetry=False)
        require(
            np.array_equal(q[k + 1], sim.data.qpos), f"trajectory mismatch {index}/{k}"
        )
    if "site" in row:
        from floating_scene import score_at

        sites = log["site"]
        require(
            sites.shape == (m, 2) and np.all(sites == row["site"]),
            "mutating assembly site",
        )
        if kit_task is None:
            check = score_at(sim, fruit, row["site"])
        else:
            check = kit_task.score(sim, sites[0], q, log, row["decisions"])
    else:
        check = final_score(sim, fruit)
    check["success"] = bool(row["stopped"] and check["success"])
    require(all(row[k] == v for k, v in check.items()), "score mismatch")
    print(index, fruit, n, check["success"], flush=True)
    return int(check["success"])


def verify(folder, checkpoint, prefix=341, partial=False, episode=0):
    plan = json.loads((folder / "plan.json").read_text())
    report = json.loads((folder / "results.json").read_text())
    require(
        plan["distribution"] in NEURAL_FACTORIES
        and plan["factory"] == NEURAL_FACTORIES[plan["distribution"]],
        "policy",
    )
    require(plan["scene"] == checksum(SCENE_PATH), "scene changed")
    require(list(plan["weights"].values()) == [checksum(checkpoint)], "weights changed")
    require(
        len(plan["fruits"]) == 10 and set(plan["fruits"]) == set(COMMANDS), "coverage"
    )
    layout, meta = distribution_spec(plan["distribution"])
    meta.update(
        lighting_plan(plan["distribution"], int(plan["seed"]), len(plan["fruits"]))
    )
    require(all(plan.get(k) == v for k, v in meta.items()), "distribution changed")
    if not partial:
        require(report["complete"] and len(report["trials"]) == 10, "incomplete")
    require(0 <= episode < len(report["trials"]), "episode out of range")
    trace = repredict(folder, plan, checkpoint, prefix, episode) if prefix else {}
    sim = Sim(render=False)
    wins = 0
    try:
        if plan["distribution"] == "floating-v1":
            from floating_scene import coverage

            require(
                all(report[k] == v for k, v in coverage(report["trials"]).items()),
                "invalid coverage",
            )
        for i, row in enumerate(report["trials"]):
            require(
                ("site" in row) == (plan["distribution"] == "floating-v1"),
                "site missing",
            )
            with np.load(folder / f"{i:02}.npz") as log:
                wins += replay(
                    sim, layout, int(plan["seed"]), plan["fruits"][i], i, row, log
                )
    finally:
        sim.close()
    require(
        report["successes"] == wins
        and report["passed"]
        == (plan["acceptance"] and report["complete"] and wins >= 7),
        "total",
    )
    return dict(
        seed=plan["seed"],
        episodes=len(report["trials"]),
        successes=wins,
        commands=sum(r["steps"] for r in report["trials"]),
        **trace,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--prefix", type=int, default=341)
    p.add_argument("--episode", type=int, default=0, help="Closed-loop replay index")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--output", type=Path)
    options = vars(p.parse_args())
    out = options.pop("output")
    data = verify(**options)
    if out:
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    print("Verified", data["successes"], "/", data["episodes"])
