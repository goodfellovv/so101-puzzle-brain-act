"""Learn placement conditioning on randomized wrist imagery, independently of release."""

import torch
from torch.nn import functional as F

from brain_act.unseen import DepthEncoder
from evaluate import checksum
from reference_policy import feature, load
from training.kit_data import OUT, prepare
from training.trio_reference import PrintReader, rotate
from training.unseen_grip_data import DATA, MODELS, RANGES


def groups(split):
    for g in range(RANGES[split][1]):
        yield torch.load(DATA / f"grip-{split}-{g:02}.pt", weights_only=True, mmap=True)


@torch.no_grad()
def data(split, m):
    x, y = [], []
    for _, view, label in groups(split):
        x.append(m.features(view.float() / 255))
        y.append(label[:, 2])
    return torch.cat(x), torch.cat(y)


def quantiles(delta):
    d = delta.abs()
    return [
        float(v) for v in torch.quantile(d, torch.tensor([0.50, 0.95, 0.99, 1.0]))
    ] + [int((d > 1.5).sum())]


@torch.no_grad()
def original():
    act = load(OUT / "k56.pt").act.core
    reader = PrintReader()
    reader.load_state_dict(torch.load(OUT / "k44.pt", weights_only=True))
    delta, miss = [], 0
    for art, views, t in groups("dev"):
        v = views.float() / 255
        patches = F.avg_pool2d(v[:, :, 6:90, 15:99], 6)
        gray = F.avg_pool2d(v[:, :, :96, 8:88].mean(1, True), 4)
        delta.append(act.contact.shift((gray - 0.4).flatten(1)).flatten() - t[:, 2])
        q = feature((patches * 2 - 1).flatten(2), reader.reliability.sigmoid())
        p = reader.prototypes(rotate(art, int(reader.direction)))
        cls = (
            (q @ p.T)
            .reshape(len(q), 4, 24)[torch.arange(len(q)), t[:, 0].long()]
            .argmax(1)
        )
        miss += int((cls != t[:, 1]).sum())
    base = quantiles(torch.cat(delta))
    print("original p50,p95,p99,max,over1.5", base, "wrong pose", miss, flush=True)
    return base


def train():
    prepare()
    MODELS.mkdir(parents=True, exist_ok=True)
    dest = MODELS / "u03.pt"
    if dest.exists():
        raise FileExistsError(dest)
    base = original()
    target = min(0.75 * base[1], 1.0)
    torch.manual_seed(477832)
    m = DepthEncoder()
    a, b = data("dev", m)
    x, y = data("train", m)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    last, best = 0, (100.0, 100.0, 100.0)
    for step in range(1, 1501):
        ids = torch.randint(len(y), (64,))
        image = x[ids]
        if step % 2:
            image = image * (
                0.95 + 0.10 * torch.rand(64, 1, 1, 1)
            ) + 0.02 * torch.randn(64, 3, 1, 1)
        out = m.layers(image).flatten()
        loss = F.smooth_l1_loss(out, y[ids], beta=0.35)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        if step in [350, 750, 1100]:
            opt.param_groups[0]["lr"] *= 0.45
        if step % 50 == 0:
            with torch.no_grad():
                delta = torch.cat([m.layers(q).flatten() for q in a.split(64)]) - b
                v = quantiles(delta)
                risk = max(0.0, v[1] - target) + max(0.0, v[0] - 0.4)
                print(
                    step, [round(p, 4) for p in v], "excess", round(risk, 4), flush=True
                )
                score = (risk, v[1], v[0])
                if score < best:
                    best, last = score, step
                    torch.save(m.state_dict(), dest)
                if risk == 0 or step - last >= 300:
                    break
    print("best", last, "target", target, "passed", best[0] == 0, checksum(dest))


if __name__ == "__main__":
    train()
