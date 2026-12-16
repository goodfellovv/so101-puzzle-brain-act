"""One unscored instruction. No simulator task target is set for this demonstration."""

import argparse
import secrets
from pathlib import Path

import numpy as np
from PIL import Image

from brain_act.router import Observation
from brain_act.vla import load
from evaluate import ACCEPTANCE_TICKS, SETTLE_TICKS, write
from sim import CUBES, JOINTS, KEYFRAMES, Sim
from task import prepare_cube, reset_scatter


def demo(command, checkpoint, light=False):
    policy = load(checkpoint)
    seed = secrets.randbits(128)
    rng = np.random.default_rng(seed)
    folder = Path("runs") / f"demo-{seed:032x}"
    folder.mkdir(parents=True)
    env = Sim(light_render=light)
    try:
        reset_scatter(env, KEYFRAMES[rng.integers(len(KEYFRAMES))], rng)
        for name in CUBES:
            face = int(rng.integers(6))
            angle = rng.integers(4) * np.pi / 2 + rng.uniform(-0.14, 0.14)
            if not prepare_cube(env, env.data.body(name), face, angle):
                raise ValueError(f"Obstructed demo layout {seed}")
        write(
            folder / "plan.json",
            {"acceptance": False, "seed": str(seed), "light_render": light},
        )
        lo, hi = np.array([env.model.actuator(j).ctrlrange for j in JOINTS]).T
        poses = [env.data.qpos.copy()]
        events = []
        actions = []
        while len(actions) < ACCEPTANCE_TICKS:
            frames = env.frames()
            obs = Observation(
                command,
                frames["top"],
                frames["wrist"],
                env.data.qpos[env._joint_qpos].copy(),
            )
            output = policy(obs)
            events.append([len(actions), policy.decision])
            if policy.decision[0] != "continue":
                print(len(actions), policy.decision, flush=True)
            if output is None:
                break
            for u in np.clip(output[: ACCEPTANCE_TICKS - len(actions)], lo, hi):
                env.step(u, render=False)
                actions.append(u)
                poses.append(env.data.qpos.copy())
        hold = env.data.ctrl[env._actuators].copy()
        for _ in range(SETTLE_TICKS):
            env.step(hold, render=False)
            poses.append(env.data.qpos.copy())
        np.savez_compressed(
            folder / "demo.npz",
            qpos=poses,
            action=np.asarray(actions).reshape(-1, 6),
            command=command,
            settle=SETTLE_TICKS,
        )
        write(
            folder / "events.json",
            {"command": command, "intent": policy.intent.tolist(), "decisions": events},
        )
        Image.fromarray(env.frames(["top"])["top"]).save(folder / "final.png")
        print(folder)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/VLA2.pt"))
    parser.add_argument("--light", action="store_true")
    demo(**vars(parser.parse_args()))
