"""U266. Read only the saved camera inputs, a site and a target."""

from pathlib import Path

import numpy as np
import torch

from brain_act.corrective_policy import InvariantPresence, ObservedSquare
from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_corrective_act import WEIGHTS
from training.unseen_grip_data import MODELS
from training.unseen_texture import read

BASE = "8db97d339d195f26d077cd698e33683e4d6d0839ce0330aaf008559602ec788e"
VISION = "7f1df03cf22bf54eb48d592ac0cedb58b77bee01235c979cd46bd047838c6885"
OUT = Path("outputs/unseen/u266")


def guarded():
    for key, sha in (("u247", WEIGHTS["u247"]), ("u264", VISION)):
        assert checksum(MODELS / f"{key}.pt") == sha
    network = ObservedSquare()
    network.presence = InvariantPresence()
    state = read(MODELS / "u247.pt")
    state.update({"presence." + k: v for k, v in read(MODELS / "u264.pt").items()})
    network.load_state_dict(state, assign=True)
    return network.eval()


def score(head, a, templates, rgb, requested):
    home, early, late = (
        torch.from_numpy(rgb).float().permute(0, 3, 1, 2).unsqueeze(1).div(255)
    )
    grid, colour, _ = a.adapt.grid(home, a.adapt.initial())
    pair = torch.stack([a.adapt.sample(v, grid, colour) for v in (early, late)], 1)
    view = a.attention.fuse(pair)
    c, f = map(int, requested[:2])
    site = torch.tensor(requested[2:4], dtype=torch.float32)[None]
    refs = templates[:, f][None]
    patch = head.patches(view, site)
    occ = head.presence(patch[:, c])
    part = torch.eye(4)[c : c + 1]
    raw = head.decide(head.signals(patch, refs), part)
    joint = head(view, site, refs, part)
    torch.testing.assert_close(joint, head.joint(raw, occ))
    return [int(x.argmax(1)) for x in (raw, occ, joint)]


@torch.inference_mode()
def main():
    prepare()
    assert checksum(MODELS / "u194.pt") == BASE
    model = load(MODELS / "u194.pt")
    head = guarded()
    results = []
    for group in range(32):
        with np.load(OUT / f"{group:02}.npz") as pack:
            for rgb, key in zip(pack["rgb"], pack["targets"], strict=True):
                decision = score(
                    head, model.act, model.brain.board.prototype, rgb, key[:4]
                )
                results.append([*key, *decision])
    values = np.asarray(results)
    assert values.shape == (384, 8)
    np.save(OUT / "audit.npy", values)
    for f in range(6):
        part = values[values[:, 1] == f]
        assert len(part) == 64 and part[:, 4].sum() == 32
        print(
            f,
            [part[part[:, 4] == yes, 5:].sum(0).astype(int).tolist() for yes in (0, 1)],
            flush=True,
        )
    negative, positive = [
        values[values[:, 4] == yes, 5:].sum(0).astype(int) for yes in (0, 1)
    ]
    ok = negative[-1] == 0 and positive[-1] >= 170 and positive[0] - positive[-1] <= 5
    print(
        "negative, positive (base, presence, joint)",
        negative,
        positive,
        "passed",
        bool(ok),
        flush=True,
    )


if __name__ == "__main__":
    main()
