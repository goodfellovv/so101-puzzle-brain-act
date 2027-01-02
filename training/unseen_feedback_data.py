"""U251. Roll in the learned correction projection in MuJoCo to label feedback."""

import hashlib

import numpy as np

from training.unseen_carry_contacts import Replay
from training.unseen_press import place
from training.unseen_safe_projection import MODEL
from training.unseen_short_decoder import DATA, hidden
from training.unseen_two_sides import START, example

SHA = "4274292bdb58755dc8309a0ea3e7cf6a5d9169bd854b08d61deba9056bd6d5f7"


def generate(env):
    with MODEL.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    with np.load(MODEL) as model:
        w, b, heads = model["w"], model["b"], model["heads"]
    for seed, n, split in [(6921794, 48, "fit"), (1398246, 16, "dev")]:
        dest = DATA / f"u251-{split}.npz"
        assert not dest.exists()
        q, targets = [], []
        for i in range(n):
            c, site, p, face, yaws = example(seed, i)
            place(env, p, face, yaws, START)
            actions = (hidden(site.astype(np.float32), w, b) @ heads[c]).reshape(-1, 6)
            obs = [env.data.qpos[:6].copy()]
            for u in actions:
                env.step(
                    np.clip(u.astype(float), *env.model.actuator_ctrlrange.T),
                    render=False,
                    telemetry=False,
                )
                obs.append(env.data.qpos[:6].copy())
            q.append(np.asarray(obs, dtype=np.float32))
            targets.append(actions)
            if (i + 1) % 16 == 0:
                print(split, i + 1, flush=True)
        np.savez(dest, q=q, targets=targets)
        print(dest, hashlib.sha256(dest.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    env = Replay()
    try:
        generate(env)
    finally:
        env.close()
