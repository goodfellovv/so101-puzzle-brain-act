"""Neural-only 30 Hz control. The audit observes the calls and cannot steer the policy."""

import hashlib

import numpy as np
import torch

from brain_act.neural import EVENTS, initial, text_input
from task import COMMANDS


def observe(sim):
    frames = sim.frames(["top", "wrist"])
    q = sim.data.qpos[sim._joint_qpos].copy()
    return (
        torch.from_numpy(frames["top"]),
        torch.from_numpy(frames["wrist"]),
        torch.tensor(q, dtype=torch.float32)[None],
    )


def control_tick(sim, net, cmd, state, bounds):
    top, wrist, q = observe(sim)
    event, goal, raw, state = net(cmd, top, wrist, q, state)
    action = np.clip(raw[0].numpy().astype(np.float64), *bounds)
    if EVENTS[event.item()] != "stop":
        sim.step(action, render=False, telemetry=False)
    return state, (top, wrist, q, event, goal, raw, action)


@torch.inference_mode()
def run_trial(
    sim, policy, fruit, path, ticks=5000, *, verbose=False, kit_task=None, snapshot=None
):
    from evaluate import SETTLE_TICKS, final_score

    command = COMMANDS[fruit] if kit_task is None else kit_task.command
    cmd = text_input(command)
    state = getattr(policy, "initial", initial)()
    bounds = sim.model.actuator_ctrlrange[sim._actuators].T
    poses = [sim.data.qpos.copy()]
    actions, raw_log, goals, events, decisions, latent = [], [], [], [], [], []
    hashes, samples = [], {}
    sites = []
    clipped = 0
    stopped = False
    calls = []

    def audit(module, inputs, outputs):
        calls.append((module, inputs, outputs))

    handles = [m.register_forward_hook(audit) for m in (policy.brain, policy.act)]
    try:
        for tick in range(ticks):
            calls.clear()
            state, record = control_tick(sim, policy, cmd, state, bounds)
            top, wrist, q, event, goal, raw, action = record
            if [m for m, _, _ in calls] != [policy.brain, policy.act]:
                raise ValueError("Both networks must run once on every tick")
            (_, b, brain), (_, a, motor) = calls
            if not (
                torch.equal(b[0], cmd)
                and torch.equal(b[1], top.permute(2, 0, 1)[None].float() / 255)
                and torch.equal(a[0], wrist.permute(2, 0, 1)[None].float() / 255)
                and torch.equal(a[1], q)
                and torch.equal(a[2], brain[1])
                and torch.equal(brain[0], event)
                and torch.equal(brain[1], goal)
                and torch.equal(motor[0], raw)
                and raw.shape == (1, 6)
                and raw.isfinite().all()
                and np.array_equal(
                    action, np.clip(motor[0][0].numpy().astype(float), *bounds)
                )
            ):
                raise ValueError("Invalid RGB -> brain -> ACT -> action path")
            event_name = EVENTS[event.item()]
            target = [int(k.argmax()) for k in goal[:, :22].split([4, 6, 4, 8], -1)]
            if goal.shape[-1] in (24, 26):
                here = goal[0, 22:24].numpy().copy()
                if not np.isfinite(here).all() or (
                    sites and not np.array_equal(here, sites[0])
                ):
                    raise ValueError("Brain changed the assembly site")
                sites.append(here)
            if kit_task is not None and tick == 0:
                # Read model outputs for the audit. They never steer the arm.
                samples["inventory"] = state[0][5][0, 6:].numpy().copy()
                samples["collection"] = goal[0, 24:].numpy().copy()
                if verbose:
                    print(
                        "network inventory", samples["inventory"].round(3), flush=True
                    )
            if event_name in ("continue", "retry") and (
                not goals or goals[-1] != target
            ):
                raise ValueError("Goal changed during an attempt")
            if event_name != "continue":
                decisions.append(
                    [tick, event_name, None if event_name == "stop" else target]
                )
            if verbose and (tick % 200 == 0 or event_name != "continue"):
                print(
                    tick,
                    event_name,
                    target,
                    int(state[1][0].argmax()),
                    state[0][3].numpy().round(3),
                    flush=True,
                )
            if tick in (0, 40, 80, 120, 225, 270, 340, 500) or event_name != "continue":
                samples[f"top{tick}"] = top.numpy()
                samples[f"wrist{tick}"] = wrist.numpy()
            hashes.append([hashlib.sha256(t.numpy()).hexdigest() for t in (top, wrist)])
            raw_log.append(raw[0].numpy().copy())
            events.append(event.item())
            if snapshot is not None and (tick % 500 == 0 or event_name != "continue"):
                snapshot(poses, goals, decisions, sites, samples)
            if event_name == "stop":
                stopped = True
                break
            if not np.array_equal(sim.data.ctrl[sim._actuators], action):
                raise ValueError("Joint targets modified")
            clipped += int(np.any(action != raw[0].numpy()))
            poses.append(sim.data.qpos.copy())
            actions.append(action)
            goals.append(target)
            latent.append([int(state[1][0].argmax()), *state[0][3][0].tolist()])
    finally:
        for h in handles:
            h.remove()
    for _ in range(SETTLE_TICKS):
        sim.advance(telemetry=False)
        poses.append(sim.data.qpos.copy())
    np.savez_compressed(
        path,
        action=np.asarray(actions).reshape(-1, 6),
        raw=raw_log,
        command=command,
        qpos=poses,
        goal=goals,
        event=events,
        latent=latent,
        sha256=hashes,
        settle=SETTLE_TICKS,
        **samples,
        **({"site": np.stack(sites)} if sites else {}),
    )
    if kit_task is not None:
        result = kit_task.score(sim, sites[0], np.asarray(poses), samples, decisions)
        result["site"] = sites[0].tolist()
    elif sites:
        from floating_scene import score_at

        result = score_at(sim, fruit, sites[0])
        result["site"] = sites[0].tolist()
    else:
        result = final_score(sim, fruit)
    result["success"] = bool(stopped and result["success"])
    return dict(
        command=command,
        steps=len(actions),
        stopped=stopped,
        clipped_ticks=clipped,
        audit={
            "cameras": len(events),
            "brain": len(events),
            "act": len(events),
            "written": len(actions),
        },
        decisions=decisions,
        **result,
    )


if __name__ == "__main__":
    import sys

    from brain_act.neural import load
    from evaluate import schedule
    from pixel_layout import layout
    from pixel_render import PixelSim

    torch.backends.nnpack.set_flags(False)
    env = PixelSim()
    try:
        seed, fruits = schedule(True)
        m = load(sys.argv[1])
        for arg in sys.argv[2:]:
            i = int(arg)
            layout(env, seed, i, fruits[i])
            print(seed, fruits[i])
            print(
                run_trial(env, m, fruits[i], f"outputs/neural/dev{i}.npz", verbose=True)
            )
    finally:
        env.close()
