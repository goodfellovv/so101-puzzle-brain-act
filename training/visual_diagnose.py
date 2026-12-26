"""Diagnostic upper bound on development data only. No robot control."""

import torch
from torch.nn import functional as F

from brain_act.jigsaw import TablePuzzle
from training.visual_camera import dataset, measure
from training.visual_tiles import OUT
from training.visual_turns import relative_target


@torch.inference_mode()
def diagnose():
    torch.set_num_threads(1)
    net = TablePuzzle()
    net.load_state_dict(torch.load(OUT / "camera.pt", weights_only=True))
    data = dataset("validation")
    print("live attention", measure(net, data))
    frames, xy, turns = data
    for trim in (0, 2):
        scores = []
        for image, centers, angles in zip(
            frames.split(16), xy.split(16), turns.split(16), strict=True
        ):
            pixels = image.float() / 255
            actual = net.focus(F.avg_pool2d(pixels, 4))
            order = torch.cdist(actual * 8, centers).argmin(-1)
            truth = centers.gather(1, order[:, :, None].expand(-1, -1, 2))
            window = net.window * ((30 - 2 * trim) / 30)
            grid = (truth[:, :, None, None] / 8 + window).flatten(1, 2) / net.scale - 1
            aligned = F.grid_sample(pixels, grid, align_corners=False)
            tiles = aligned.unflatten(2, (4, 24)).transpose(1, 2)
            result = net.puzzle(tiles).argmax(-1)
            correct = result == relative_target(order, angles.gather(1, order))
            scores.append(correct)
        ok = torch.cat(scores)
        print(
            "diagnostic only",
            "trim",
            trim,
            "pieces",
            int(ok.sum()),
            "full",
            int(ok.all(1).sum()),
        )


if __name__ == "__main__":
    diagnose()
