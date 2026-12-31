"""Estimate reliability of the two in-hand encoders. Use only D040 for updates."""

import torch
from torch.nn import functional as F

import grip_fusion
from brain_act.kit import load
from evaluate import checksum
from reference_policy import feature
from training.kit_data import OUT, prepare
from training.trio_balance import Check, observations


@torch.no_grad()
def observations_pair(x, identity, encoder, state):
    query = feature(x[:, :588].reshape(-1, 3, 196), state["reliability"])
    logits = 48 * query @ state["grip"].flatten(0, 2).T
    conditioned = logits.reshape(len(x), 12, 24)[torch.arange(len(x)), identity]
    return torch.stack([encoder(x), conditioned], -1)


def scale(logits, identity, weights):
    return (logits * weights.exp()[identity // 4, None, :]).sum(-1)


@torch.no_grad()
def verify(path, check):
    net = grip_fusion.load(path)
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    reader = net.act.core.contact.read

    def predict(x, identity):
        pieces = []
        for cropped, ids in zip(x.split(32), identity.split(32), strict=True):
            goals = torch.zeros(len(ids), 27)
            goals[:, :4] = torch.eye(4)[ids % 4]
            goals[:, 24:] = torch.eye(3)[ids // 4]
            banks = net.act.references(goals)
            y = torch.func.functional_call(reader, {"bank": banks}, (cropped,))
            pieces.append(y)
        observed = torch.cat(pieces)
        expected = scale(
            observations_pair(x, identity, reader.general, state),
            identity,
            state["scale"],
        )
        torch.testing.assert_close(observed, expected, rtol=0.0001, atol=0.00012)
        return observed

    print("reload", checksum(path), flush=True)
    return check(predict, conditioned=True)


def train():
    prepare()
    torch.manual_seed(994827)
    model = load(OUT / "k39.pt")
    refs = torch.load(OUT / "k56.pt", weights_only=True, map_location="cpu", mmap=True)
    state = {
        "base": model.state_dict(),
        "grip": refs["grip"],
        "reliability": refs["reliability"],
    }
    scale_log = torch.nn.Parameter(torch.zeros(3, 2))
    opt = torch.optim.Adam([scale_log], lr=0.04)
    encoder = model.act.contact.read
    score = Check(model.act)
    data, targets = observations(False)
    best, last = None, 0
    destination = OUT / "k62.pt"
    if destination.exists():
        raise FileExistsError(destination)

    def predict(x, ids):
        return scale(observations_pair(x, ids, encoder, state), ids, scale_log)

    for it in range(401):
        if it % 25 == 0:
            print(it, scale_log.detach().exp().numpy().round(2).tolist(), flush=True)
            okay, metric = score(predict, conditioned=True)
            if best is None or metric > best:
                last, best = it, metric
                torch.save(dict(state, scale=scale_log.detach()), destination)
            if okay or it - last >= 150 or it == 400:
                break
        ids = torch.randint(len(data), (192,))
        rgb = data[ids, :588].reshape(-1, 3, 14, 14)
        transform = torch.eye(2, 3)[None].repeat(len(ids), 1, 1)
        transform[:, :, 2] = torch.randn(len(ids), 2) * 0.051
        grid = F.affine_grid(transform, rgb.shape, align_corners=False)
        rgb = F.grid_sample(rgb, grid, padding_mode="border", align_corners=False)
        rgb = (
            rgb * (1 + 0.07 * torch.randn(len(ids), 1, 1, 1))
            + 0.075 * torch.randn(len(ids), 3, 1, 1)
        ).clamp(-1, 1)
        inp = torch.cat([rgb, 2 * (rgb - rgb.mean(1, True))], 1).flatten(1)
        logits = predict(inp, targets[ids, 2])
        loss = F.cross_entropy(logits, targets[ids, 0])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("best step", last, "gate", bool(best[0]), flush=True)
    assert verify(destination, score)[1] == best


if __name__ == "__main__":
    train()
