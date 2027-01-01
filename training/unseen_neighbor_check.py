"""U31. Score free pieces only. The 3 mm and 10 degree gate is from K53."""

import numpy as np
import torch

from reference_policy import load
from training.kit_data import OUT, prepare
from training.neural_priority import SITES
from training.unseen_neighbors import DEST


def predict(act, views, target):
    a, b, c = views.float().permute(0, 1, 4, 2, 3).unbind(1)
    v = act.attention
    grid, color, _ = act.adapt.grid(a / 255, act.adapt.initial().expand(len(a), -1))
    pair = torch.stack([act.adapt.sample(x / 255, grid, color) for x in (b, c)], 1)
    frame = (v.fuse(pair) - 0.55) * 3
    att, ix, h, _, _ = v.retrieve(frame)
    truth = target[:, :, 4].long()
    key = att.gather(1, truth[..., None].expand(-1, -1, att.shape[-1]))
    coords = SITES[ix] + h[:, :, 1:3] * 0.008
    initial = key @ torch.cat([coords, h[:, :, 3:]], -1)
    center = key @ (v.positions[ix] + 4 * h[:, :, 1:3])
    grid = (act.window + center.reshape(-1, 1, 1, 2) - 79.5) / 80
    patch = torch.nn.functional.grid_sample(
        frame.repeat_interleave(4, 0), grid, align_corners=False
    )
    query = torch.cat([center, initial[:, :, 2:]], -1)
    detail = act.focus(patch, query.reshape(-1, 4)).view(-1, 4, 4)
    where = initial[:, :, :2] + detail[:, :, :2] * 0.004
    theta = torch.atan2(detail[:, :, 3], detail[:, :, 2])
    dyaw = (theta - 4 * target[:, :, 3]).cos().clamp(-1, 1).acos() * 45 / torch.pi
    before = (initial[:, :, :2] - target[:, :, :2]).norm(dim=-1) * 1000
    dist = (where - target[:, :, :2]).norm(dim=-1) * 1000
    return torch.stack([before, dist, dyaw], -1)


@torch.inference_mode()
def run():
    prepare()
    act = load(OUT / "k56.pt").act.core
    truth = torch.tensor(np.load(DEST / "labels.npy"), dtype=torch.float32)
    rows = []
    for i in range(0, len(truth), 32):
        frames = torch.from_numpy(np.load(DEST / f"views-{i:03}.npy", mmap_mode="c"))
        for j in range(0, len(frames), 2):
            rows.append(predict(act, frames[j : j + 2], truth[i + j : i + j + 2]))
        print(i + 32, "frames", flush=True)
    values = torch.cat(rows)
    np.save(DEST / "scores.npy", values.numpy())
    need = False
    for done in range(4):
        ok = (truth[..., 5].sum(-1, True) == done) & (truth[..., 5] == 0)
        before, d, yaw = values[ok].unbind(1)
        miss = (d >= 3) | (yaw >= 10)
        need |= (
            float(miss.float().mean()) > 0.03 or float((d > 10).float().mean()) > 0.01
        )
        print(
            "completed",
            done,
            "n",
            len(d),
            "miss",
            int(miss.sum()),
            "gross",
            int((d > 10).sum()),
            "before",
            int((before > 10).sum()),
            "p95",
            round(float(d.quantile(0.95)), 3),
            "angle",
            round(float(yaw.quantile(0.95)), 3),
            flush=True,
        )
    print("actionable", need)


if __name__ == "__main__":
    run()
