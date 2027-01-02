"""One-time print registration. This module is never imported by the robot policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from sticker_registration import validate

SHOTS = ("pz", "nz", "px", "nx", "py", "ny")
MIN_SCORE = 0.65
MIN_LEAD = 0.02


def photos(folder):
    """Fixed field of view of 88 mm, four 40 mm blocks on 44 mm centres."""
    cells = []
    for side in SHOTS:
        with Image.open(folder / (side + ".jpg")) as raw:
            if raw.width != raw.height or not 192 <= raw.width <= 4096:
                raise ValueError(f"{side}: expected a square 192..4096 image")
            im = ImageOps.exif_transpose(raw).convert("RGB")
            unit = im.width / 88
            tiles = []
            for v in (2, 46):
                for u in (2, 46):
                    box = tuple(unit * a for a in (u, v, u + 40, v + 40))
                    tiles.append(
                        np.asarray(im.resize((16, 16), Image.Resampling.LANCZOS, box))
                    )
            cells.append(tiles)
    return np.asarray(cells, np.uint8).transpose(1, 0, 2, 3, 4).copy()


def features(x, projections):
    """Reuse the two learned print encoders. Match spatial detail and overall colour."""
    import torch
    from torch.nn import functional as F

    from training.trio_projection import rows

    feats = []
    for w in projections:
        y = F.linear(rows(x), w)
        detail = y - y.mean(-1, keepdim=True)
        for z, weight in ((detail, 1.0), (y, 0.5)):
            feats.append(F.normalize(z.flatten(1), dim=-1) * weight)
    return F.normalize(torch.cat(feats, dim=-1), dim=-1)


def recognize(package, archive, card_path, observations):
    import torch

    from reference_setup import card

    if observations.dtype != np.uint8 or observations.shape != (4, 6, 16, 16, 3):
        raise ValueError("Expected RGB chips in physical order")
    with torch.inference_mode():
        labels = json.loads(card_path.read_text())
        ref, _ = card(archive, labels)
        variants = torch.stack([ref.rot90(k, (-2, -1)) for k in range(4)], 1)
        x = torch.from_numpy(observations).flatten(0, 1).permute(0, 3, 1, 2)
        query = x.float() / 127.5 - 1
        z = features(
            torch.cat([variants.flatten(0, 1), query]), package["projections"][:2]
        )
        scores, addresses = (z[96:] @ z[:96].T).topk(2)
        indices = addresses[:, 0]
        labels = indices // 4
        layout = torch.stack((labels % 6, labels // 6, indices % 4), -1).reshape(
            4, 6, 3
        )
        peak = scores[:, 0]
        lead = peak - scores[:, 1]
        uncertain = (
            ~torch.isfinite(scores).all(-1) | (peak < MIN_SCORE) | (lead < MIN_LEAD)
        )
        problems = [
            f"block {i // 6 + 1}, {SHOTS[i % 6]}: score {peak[i]:.3f}, gap {lead[i]:.3f}"
            for i in uncertain.nonzero().flatten().tolist()
        ]
        candidate = layout.tolist()
        try:
            validate(candidate)
        except ValueError as exc:
            problems.append(str(exc))
        return {
            "accepted": not problems,
            "issues": problems,
            "candidate": candidate,
            "similarity": peak.tolist(),
            "margin": lead.tolist(),
        }


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", required=True, type=Path, nargs=2, metavar=("ZIP", "CARD"))
    p.add_argument("--shots", required=True, type=Path)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    feed = photos(args.shots)
    package = torch.load(args.package, map_location="cpu", mmap=True, weights_only=True)
    guess = recognize(package, *args.kit, feed)
    if not guess["accepted"]:
        raise SystemExit(
            "Check the six images before registration. " + " / ".join(guess["issues"])
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(guess["candidate"], f, indent=2)
    print(
        "accepted",
        args.output,
        "min score",
        min(guess["similarity"]),
        "min lead",
        min(guess["margin"]),
    )


if __name__ == "__main__":
    main()
