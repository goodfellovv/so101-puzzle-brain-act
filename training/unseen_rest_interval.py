"""U306. Compare visual return on each archived intervention and its settling period."""

import argparse
import hashlib

import numpy as np

from evaluate import SETTLE_TICKS, checksum
from training.closed_mount import RandomMount
from training.unseen_moved_audit import TEMP, data, make, prints
from training.unseen_moved_scene import SEED, change_scene


def render(k):
    from pixel_layout import layout

    env = make(k)
    try:
        rig = RandomMount(env)
        for i in range(3 * k, 3 * k + 3):
            meta, q, commands, hashes, final = data(i)
            layout(env, SEED, i, None)
            rig.vary(SEED, i)
            patches = []
            extra = []
            assert meta["stop"] and SETTLE_TICKS == 30
            for t, (pos, ctrl) in enumerate(zip(q, commands, strict=True)):
                if t == 1:
                    change_scene(env, i, meta["cell"], np.array(meta["site"]), i % 6)
                np.testing.assert_array_equal(env.data.qpos, pos)
                pixels = env.frames(["top"])["top"]
                assert hashlib.sha256(pixels.tobytes()).hexdigest() == hashes[t, 0]
                patches.append(pixels[1::4, 1:97:4].copy())
                if t + 1 < len(commands):
                    env.step(ctrl[12:18].copy(), render=False, telemetry=False)
            for _ in range(SETTLE_TICKS):
                env.advance(telemetry=False)
                pixels = env.frames(["top"])["top"]
                patches.append(pixels[1::4, 1:97:4].copy())
                extra.append(env.data.qpos.copy())
            np.testing.assert_array_equal(env.data.qpos, final)
            dest = TEMP / f"interval{i:02}.npz"
            np.savez(dest, patches=patches, extra=extra)
            print(
                i, "verified", len(q), "extra", len(extra), checksum(dest), flush=True
            )
    finally:
        env.close()


def evaluate():
    import torch

    from brain_act.closed import Opportunity, PairedRest
    from brain_act.corrective_policy import ReturnView
    from training.kit_data import prepare
    from training.unseen_return import base
    from training.unseen_return_replay import SHA, first_request, valid
    from training.unseen_texture import read
    from training.unseen_visual_return import PATH

    prepare()
    assert checksum(PATH) == SHA
    before = base(PairedRest(), "idle")
    head = base(Opportunity(), "opportunity")
    after = ReturnView().eval()
    after.load_state_dict(read(PATH))
    exact = close = returned = 0
    with torch.inference_mode():
        for i in range(12):
            row, q, _, _, final = data(i)
            with np.load(TEMP / f"interval{i:02}.npz") as f:
                states = np.concatenate([q, f["extra"]])
                patches = (
                    torch.from_numpy(f["patches"]).permute(0, 3, 1, 2).float() / 255
                )
            assert len(patches) == len(states) == len(q) + 30
            np.testing.assert_array_equal(states[-1], final)
            old, new = [first_request(net, head, patches) for net in (before, after)]
            exact += int(old == len(q) - 1)
            good = valid(states, new, states[0])
            returned += int(good is True)
            close += int(new is not None and abs(new - (len(q) - 1)) <= 18)
            print(
                i,
                "previous",
                old,
                "observed",
                row["ticks"] - 1,
                "new",
                new,
                "returned",
                good,
                flush=True,
            )
    print(
        "original, agreement, returned",
        exact,
        close,
        returned,
        "passed",
        exact == close == returned == 12,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("tiles", "render", "evaluate"))
    p.add_argument("index", type=int, nargs="?")
    args = p.parse_args()
    if args.job == "tiles":
        prints()
    elif args.job == "render":
        render(args.index)
    else:
        evaluate()
