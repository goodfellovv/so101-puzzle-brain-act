"""Learn intermediate-cell goals and verify occupancy predictions on top camera frames."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import Controller
from pixel_layout import sample
from pixel_render import PixelSim
from training.neural_blockage import SPOTS
from training.neural_core import fit, hot
from training.neural_priority import SITES
from training.neural_readout import C


def features(p):
    proximity = (
        (0.073 - (p - p.new_tensor([0.24, 0])).abs().amax(-1)).mul(156).sigmoid()
    )
    d = torch.cdist(p, torch.as_tensor(SPOTS, dtype=p.dtype))
    return torch.cat([proximity[..., None], d * 6, (0.023 - d).mul(320).sigmoid()], -1)


def train(m):
    m.visual.weight.data.copy_(features(SITES))
    opt = torch.optim.AdamW(m.request.parameters(), lr=0.009)
    for it in range(1600):
        obj = torch.rand(512, 4)
        obj[:256] = (obj[:256] - 0.65).mul(17).sigmoid()
        done = torch.rand_like(obj) < 0.30
        skip = torch.rand_like(obj) < 0.22
        val = obj - 2 * (done | skip).float()
        _, g = val.max(1)
        g[(val > 0.50).sum(1) < 2] = 4
        status = done.float() * 0.86 + torch.rand_like(obj) * 0.14
        x = torch.cat([obj, status, skip.float()], 1)
        logits = m.request(x)
        opt.zero_grad()
        penalty = F.softplus(logits[:, :4] - logits[:, 4:] + 7) * (done | skip)
        (F.cross_entropy(logits, g) + penalty.mean()).backward()
        opt.step()
        if it == 1250:
            opt.param_groups[0]["lr"] *= 0.2
    opt = torch.optim.AdamW(m.vacancy.parameters(), lr=0.009)
    for _ in range(800):
        x = torch.rand(512, 4) * 2.1
        opt.zero_grad()
        F.smooth_l1_loss(m.vacancy(x).flatten(), x.min(1).values, beta=0.03).backward()
        opt.step()
    direct, req, loc = torch.cartesian_prod(
        torch.arange(5), torch.arange(5), torch.arange(4)
    ).T
    park = (req < 4) & (direct < 4)
    goal = torch.stack(
        [torch.where(park, req, direct), torch.where(park, loc + 4, direct % 4)], 1
    )
    fit(
        m.assign, torch.cat([hot(direct, 5), hot(req, 5), hot(loc, 4)], 1), goal, [5, 8]
    )
    a, b, c = torch.cartesian_prod(
        torch.arange(11), torch.arange(2), torch.arange(11)
    ).T
    y = (a >= 5) & (b == 1) & (c >= 6)
    fit(m.confirm, torch.stack([a / 10, b, c / 10], 1), y.long()[:, None], [2])
    with torch.no_grad():
        torch.manual_seed(873151)
        x = torch.rand(32768, 4)
        status = (torch.rand(32768, 8) < 0.4).float()
        k = m.request(torch.cat([x, status], 1)).argmax(1)
        invalid = ((status[:, :4] + status[:, 4:]) * hot(k, 5)[:, :4]).sum(1) > 0
        print("invalid", int(invalid.sum()), flush=True)
        assert not invalid.any()


@torch.no_grad()
def check(net):
    from pixel_layout import layout

    sim = PixelSim()
    m = net.brain
    y = []
    records = []
    try:
        for i in range(512):
            layout(sim, 517069, i, "яблоко")
            img = (
                torch.tensor(sim.frames(["top"])["top"]).permute(2, 0, 1).float() / 255
            )
            records.append(img)
            if len(records) == 8:
                pair = torch.stack(records)[:, None].expand(-1, 2, -1, -1, -1)
                a, ix, _, _ = m.view(pair)
                v = a @ m.temporary.visual(ix)
                empty = torch.zeros(8, 4)
                obj, cell = m.temporary(
                    v, empty, empty, hot(torch.zeros(8, dtype=torch.long), 5)
                )
                y.extend(torch.stack([obj.argmax(1), cell.argmax(1)], 1).tolist())
                records.clear()
    finally:
        sim.close()
    p = np.stack([sample(517069, i)[0] for i in range(512)])
    near = np.abs(p - [0.24, 0]).max(-1) < 0.073
    required = near.sum(1) > 1
    obj, cell = np.array(y).T
    park = cell >= 4
    useful = park & near[np.arange(512), obj]
    safe = (np.linalg.norm(p - SPOTS[cell - 4, None], axis=-1).min(1) > 0.065) & park
    print(
        "required",
        int(required.sum()),
        "recalled",
        int((required & useful).sum()),
        "park",
        int(park.sum()),
        "safe",
        int(safe.sum()),
        flush=True,
    )
    return (
        required & useful
    ).sum() >= 0.90 * required.sum() and safe.sum() >= 0.95 * park.sum()


if __name__ == "__main__":
    torch.manual_seed(935736)
    torch.backends.nnpack.set_flags(False)
    net = Controller().eval()
    base = torch.load(C + "forecast.pt", weights_only=True)
    delta = net.brain.load_state_dict(
        {k[6:]: v for k, v in base.items() if k.startswith("brain.")}, strict=False
    )
    assert not delta.unexpected_keys and all(
        k.startswith("temporary.") for k in delta.missing_keys
    )
    train(net.brain.temporary)
    if check(net):
        torch.save(net.brain.state_dict(), C + "space.pt")
