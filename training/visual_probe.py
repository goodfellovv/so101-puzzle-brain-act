"""One held-out illustration, fixed checkpoints and seeds. No optimization."""

import hashlib

import torch

from brain_act.jigsaw import ContrastPuzzle, RelativePuzzle
from training.visual_camera import measure as camera_score
from training.visual_camera_data import generate
from training.visual_sets import PROBE, fruit
from training.visual_tiles import OUT, measure, validation
from training.visual_turns import draw

TILES = "fa92ec452e692b212aee18eecfdb4ac664efce93b6f1cc5b7d076b53c68766d2"
CAMERA = "ed4176e805f953ea677eb0a4cdefcaaf87305d63195765b2099cc01ea4f95001"
TILE_SEED = 308010
CAMERA_SEED = 809172


def frozen(model, name, digest):
    path = OUT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Different weights at {path}, use the archived V09 files")
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def score():
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    pieces = frozen(RelativePuzzle(), "turns.pt", TILES)
    camera = frozen(ContrastPuzzle(), "contrast.pt", CAMERA)
    for k, v in pieces.state_dict().items():
        torch.testing.assert_close(camera.puzzle.state_dict()[k], v, rtol=0, atol=0)
    print("tiles", TILES, "camera", CAMERA, flush=True)
    data = fruit(PROBE)[None].float() / 255
    a = measure(pieces, validation(data, TILE_SEED, draw))
    print("tiles", TILE_SEED, a, "passed", a["full"] >= 0.70 * a["n"], flush=True)
    b = camera_score(camera, generate(CAMERA_SEED, 128, (PROBE,)))
    ok = b["within_3px"] >= 0.90 * b["n"] and b["full"] >= 0.60 * b["n"]
    print("camera", CAMERA_SEED, b, "passed", ok, flush=True)


if __name__ == "__main__":
    score()
