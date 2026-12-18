"""One observation and one fresh neural motor output per control tick."""

import hashlib
from dataclasses import asdict

import numpy as np

from task import COMMANDS


def run_trial(sim, policy, fruit, path, ticks=5000, *, verbose=False):
    from evaluate import SETTLE_TICKS, final_score

    command = COMMANDS[fruit]
    policy.reset()
    poses = [sim.data.qpos.copy()]
    actions, targets, checksum, samples, memory = [], [], [], [], []
    counters = {"network": 0, "camera": 0}
    stopped = False

    def audit(module, inputs, out):
        frame = inputs[0][0].permute(1, 2, 0).numpy()
        if not np.array_equal(np.rint(frame * 255).astype(np.uint8), wrist):
            raise ValueError("ACT did not receive this tick's wrist image")
        if not np.array_equal(inputs[1].numpy(), q.astype(np.float32)):
            raise ValueError("ACT did not receive measured q")
        counters["network"] += 1
        raw[:] = out[0].numpy()

    handle = policy.act.register_forward_hook(audit)
    raw = np.empty(6)
    try:
        for i in range(ticks):
            obs = sim.frames(["wrist", "top"] if i % 5 == 0 else ["wrist"])
            wrist = obs["wrist"]
            q = sim.data.qpos[sim._joint_qpos].copy()
            counters["camera"] += 1
            prev = policy.act.token
            u = policy.step(command, obs.get("top"), wrist, q, i)
            if verbose and (
                i % 100 == 0 or prev != policy.act.token or policy.decisions[-1][0] == i
            ):
                print(
                    i,
                    policy.decisions[-1],
                    policy.act.token,
                    round(policy.brain.progress, 3),
                    round(policy.brain.success, 3),
                    [int(c["success"]) for c in final_score(sim, fruit)["cells"]],
                    flush=True,
                )
            if u is None:
                stopped = True
                break
            if (
                counters["network"] != i + 1
                or not np.array_equal(raw, u)
                or u.shape != (6,)
                or not np.isfinite(u).all()
            ):
                raise ValueError("Invalid network -> actuator path")
            if i in (0, 40, 80, 120, 225, 541) or policy.decisions[-1][0] == i:
                samples.append((i, wrist.copy()))
            checksum.append(hashlib.sha256(wrist.tobytes()).hexdigest())
            memory.append(
                [
                    policy.act.token,
                    policy.act.age,
                    policy.brain.progress,
                    policy.brain.success,
                ]
            )
            targets.append(list(asdict(policy.goal).values()))
            sim.step(u, render=False)
            if not np.array_equal(sim.data.ctrl[sim._actuators], raw):
                raise ValueError("Actuator targets changed")
            poses.append(sim.data.qpos.copy())
            actions.append(u.copy())
    finally:
        handle.remove()
    for _ in range(SETTLE_TICKS):
        sim.advance()
        poses.append(sim.data.qpos.copy())
    np.savez_compressed(
        path,
        action=np.asarray(actions).reshape(-1, 6),
        qpos=poses,
        command=command,
        settle=SETTLE_TICKS,
        goal=targets,
        sha256=checksum,
        latent=memory,
        **{f"wrist{i}": frame for i, frame in samples},
    )
    result = final_score(sim, fruit)
    result["success"] = bool(stopped and result["success"])
    return dict(
        command=command,
        steps=len(actions),
        stopped=stopped,
        clipped_ticks=0,
        audit=counters,
        decisions=policy.decisions,
        **result,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from brain_act.pixel import load
    from evaluate import schedule
    from pixel_layout import layout
    from pixel_render import PixelSim

    s = PixelSim()
    try:
        seed, fruit = schedule(True)
        idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        layout(s, seed, idx, fruit[idx])
        print(seed, fruit[idx])
        print(
            run_trial(
                s,
                load(sys.argv[1]),
                fruit[idx],
                Path("outputs/pixel/dev.npz"),
                verbose=True,
            )
        )
    finally:
        s.close()
