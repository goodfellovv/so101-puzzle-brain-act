"""Fit collection-aware pickup and site values. No pose inputs at deployment."""

import argparse

import torch

from brain_act.kit import Destination, load
from sim import CELL_CENTERS
from training.kit_data import OUT, dataset, prepare
from training.neural_priority import SITES


@torch.no_grad()
def fit(old, partial):
    model = Destination(partial)
    for name in ("support", "location", "refine"):
        getattr(model, name).load_state_dict(getattr(old, name).state_dict())
    model.prior.copy_(old.prior)
    # Simulate the return of using a source and area under noisy membership.
    occ = model.support.weight.flatten()
    risk = occ[torch.randint(len(occ), (32768, 4))]
    member = torch.randint(2, (len(risk),)).float()
    signal = (member + 0.06 * torch.randn_like(member)).clamp(0, 1)
    target = -(risk[:, 1:].sum(1) + 0.045 * risk[:, 0]) * 144 - (1 - member) * 412
    design = torch.stack([risk[:, 0], risk.sum(1), signal, torch.ones_like(signal)], 1)
    if partial:
        dest = old.location.weight.T[None] + torch.tensor(CELL_CENTERS)[:, None]
        mean = torch.zeros_like(model.footprint.weight)
        for _ in range(24):
            p = SITES + 0.008 * (torch.rand_like(SITES) - 0.5)
            d = (p[:, None, None] - dest).abs().amax(-1)
            margin = 0.047 + torch.rand(len(p), 1, 1) * 0.008
            mean.add_((d < margin).float().flatten(1) / 24)
        model.footprint.weight.copy_(mean)
        local = mean.flatten()[torch.randint(mean.numel(), risk.shape)]
        target = (
            0.50 * target
            - (local[:, 1:].sum(1) + 0.026 * local[:, 0]) * 144
            - (1 - member) * 240
        )
        design = torch.cat(
            [design[:, :3], local[:, :1], local.sum(1, True), design[:, -1:]], 1
        )
    w = torch.linalg.lstsq(design.double(), target.double()).solution
    model.score.weight.copy_(w[:-1][None])
    model.score.bias.copy_(w[-1:])
    return model


@torch.inference_mode()
def measure(old, new):
    images, labels = dataset("dev")
    values = [[], []]
    for x, y in zip(images[:, 0].split(8), labels.split(8), strict=True):
        _, ix, h, identity, belief = old.view.retrieve((x.float() / 255 - 0.55) * 3)
        xy = SITES[ix[:, :4]] + h[:, :4, 1:3] * 0.008
        true = y[:, :, 4].long()
        logits, _ = old.inventory(h, identity)
        for k in (0, 1):
            present = true // 4 == k
            live = present.any(-1)
            collection = torch.eye(2)[[k]].expand(len(x), -1)
            for results, site in zip(
                values,
                [
                    old.site(old.slots[None].expand(len(x), -1, -1), ix),
                    new(belief, ix, collection, logits[:, k : k + 1].sigmoid()),
                ],
                strict=True,
            ):
                prior = (site[:, None, 2:] @ belief)[:, 0, k * 4 : (k + 1) * 4]
                obs = torch.stack(
                    [
                        torch.zeros_like(prior),
                        torch.zeros_like(prior),
                        prior,
                        logits[:, k].sigmoid(),
                    ],
                    -1,
                )
                pick = old.outcome(obs[:, None], torch.zeros(len(x), 4, 12))[0][
                    :, 0
                ].argmax(1)
                lifted = (true == pick[:, None] + k * 4) & present
                dist = (y[:, :, :2] - site[:, None, :2]).abs().amax(2) * 1000
                dest = site[:, None, :2] + torch.tensor(CELL_CENTERS)
                local = (y[:, :, None, :2] - dest[:, None]).abs().amax(-1) * 1000
                wanted = (
                    torch.nn.functional.one_hot(true, 8).amax(1)[:, k * 4 : (k + 1) * 4]
                ).bool()
                obstacle = local.masked_fill(
                    lifted[:, :, None] | ~wanted[:, None], 1000
                ).amin((1, 2))
                risk = torch.stack(
                    [
                        dist.masked_fill(present, 1000).amin(1),
                        dist.masked_fill(lifted, 1000).amin(1),
                        (xy - site[:, None, :2]).abs().amax(2).amin(1) * 1000,
                        obstacle,
                        present.all(-1).float(),
                    ],
                    1,
                )
                results.append(risk[live])
    scores = []
    footprints = []
    for title, v in zip(["old", "new"], values, strict=True):
        r = torch.cat(v)
        nr = (r < 69).sum(0)
        danger = r[:, 3] < 48
        full = danger & (r[:, 4] > 0)
        footprints.append([int(danger.sum()), int(full.sum())])
        print("under 48 and full", footprints[-1])
        print(
            title,
            "tasks",
            len(r),
            "foreign obstacles",
            int(nr[0]),
            "all after first",
            int(nr[1]),
            "initial occupied peaks",
            int(nr[2]),
            flush=True,
        )
        scores.append((nr[:2].float() / len(r)).tolist())
    if hasattr(new, "footprint"):
        a, b = footprints
        return b[0] * 3 <= a[0] and b[0] <= 20 and b[1] <= a[1] + 2
    a, b = scores
    return b[0] * 3 <= a[0] and b[0] <= 0.03 and b[1] <= 0.05


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    partial = parser.parse_args().partial
    prepare()
    torch.manual_seed(710903)
    net = load(OUT / "k07.pt")
    site = fit(net.brain.site, partial)
    ok = measure(net.brain, site)
    print("gate", ok, flush=True)
    if ok:
        net.brain.site = site
        torch.save(net.state_dict(), OUT / ("k10.pt" if partial else "k09.pt"))


if __name__ == "__main__":
    main()
