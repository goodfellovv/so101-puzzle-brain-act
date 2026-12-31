"""K67. Cache both neural features and RGB affinities before training the final MLP."""

import torch
from torch.nn import functional as F

import placement_policy
from brain_act.kit import load
from evaluate import checksum
from training.kit_data import OUT, prepare
from training.placement_fit import BASE, datasets, objective, rates

SOURCE = OUT / "k66.pt"
DEST = OUT / "k67.pt"


@torch.no_grad()
def cache(model, data):
    x, y = data
    rows = []
    for batch in x.split(32):
        a, b = batch.unbind(1)
        rows.append(model.features(torch.cat([a, b, 4 * (a - b)], 1)))
    return torch.cat(rows), y


def train():
    prepare()
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.manual_seed(257388)
    board = load(SOURCE).brain.board
    train, dev = datasets(board)
    initial = rates(load(BASE).brain.board, dev)
    print("base", initial, flush=True)
    model = placement_policy.PatchVerifier(board.verify)
    batches = [cache(model, group) for group in train]
    held = [cache(model, group) for group in dev]
    opt = torch.optim.AdamW(model.judge.parameters(), lr=0.002)
    print("features", [x.shape for x, _ in batches], flush=True)

    @torch.no_grad()
    def metrics():
        stats = []
        for i, (x, y) in enumerate(held):
            hit = model.classify(x).flatten() > 0
            groups = [y == k for k in range(5 if i == 0 else 3)]
            if i:
                groups.append(y >= 3)
            stats.extend(float(hit[mask].float().mean()) for mask in groups)
        return stats

    original = torch.load(SOURCE, weights_only=True, mmap=True)
    best, last = None, 0
    for it in range(1, 1801):
        inputs = []
        for (x, y), n, upto in zip(batches, [96, 64], [1, 0], strict=True):
            ids = torch.randint(len(y), (n,))
            inputs.append((x[ids], (y[ids] <= upto).float()))
        features, labels = (torch.cat(v) for v in zip(*inputs, strict=True))
        score = model.classify(features).flatten()
        loss = F.binary_cross_entropy_with_logits(score, labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 50 == 0:
            metric = metrics()
            excess, risk = objective(metric, initial)
            now = excess + max(0.0, metric[3] - initial[3]), risk
            print(
                it,
                [round(v, 4) for v in metric],
                "excess",
                round(now[0], 5),
                flush=True,
            )
            if best is None or now < best:
                best, last, expected = now, it, metric
                torch.save({"model": original, "judge": model.judge.state_dict()}, DEST)
            if best[0] == 0 or it - last >= 400:
                break
    print("best", last, "gate", best[0] == 0, checksum(DEST), flush=True)
    net = placement_policy.load(DEST)
    assert rates(net.brain.board, dev) == expected
    motor = load(BASE).act.state_dict()
    for k, v in net.act.state_dict().items():
        assert torch.equal(motor[k], v)
    print("rehydrated predictions and all ACT tensors match")


if __name__ == "__main__":
    train()
