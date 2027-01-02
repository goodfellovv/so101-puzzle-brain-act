"""U269. Return detection alone, on every U256 observation up to STOP."""

import hashlib

import numpy as np
import torch

from brain_act.closed import Opportunity, PairedRest
from brain_act.corrective_policy import ReturnView
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_moved_audit import TEMP, data
from training.unseen_return import base
from training.unseen_return_replay import SHA, first_request, valid
from training.unseen_texture import read
from training.unseen_visual_return import PATH


def patches(i, n, hashes):
    result = []
    with (TEMP / f"{i:02}.rgb").open("rb") as f:
        for t in range(n):
            pixels = f.read(240 * 320 * 3)
            assert hashlib.sha256(pixels).hexdigest() == hashes[t, 0]
            rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(240, 320, 3)
            result.append(rgb[1::4, 1:97:4].copy())
            f.seek(240 * 320 * 3, 1)
    return torch.from_numpy(np.stack(result)).permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def main():
    prepare()
    assert checksum(PATH) == SHA
    before = base(PairedRest(), "idle")
    after = ReturnView().eval()
    after.load_state_dict(read(PATH))
    heads = base(Opportunity(), "opportunity")
    ok = early = count = 0
    for i in range(12):
        row, q, _, sha, _ = data(i)
        rgb = patches(i, len(q), sha)
        old = first_request(before, heads, rgb)
        new = first_request(after, heads, rgb)
        assert row["stop"] and old == len(q) - 1
        status = valid(q, new, q[0])
        ok += int(status is True)
        early += int(status is False)
        count += len(rgb)
        print(i, old, new, status, flush=True)
    print(
        "verified",
        count,
        "returns",
        ok,
        "early",
        early,
        "passed",
        bool(ok >= 11 and not early),
        flush=True,
    )


if __name__ == "__main__":
    main()
