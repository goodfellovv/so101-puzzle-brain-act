"""Smallest logit changes under an empirical feature covariance on the training set."""

from copy import deepcopy

import torch

from brain_act.neural import load
from training.neural_competition import proposals
from training.neural_dagger import check, reference
from training.neural_readout import C


def train(m, x, y):
    bx, by = reference(m, 0)
    with torch.no_grad():
        hard, scores, d = proposals(m, x[-1:], y[-1:])
        hidden = m.identify[:4](hard)
        train = []
        for i in range(0, 320, 16):
            raw, _, _ = proposals(m, x[i : i + 16], y[i : i + 16])
            train.append(m.identify[:4](raw).flatten(0, 1))
        z = torch.cat(train)
        cov = z.T @ z / len(z)
        inv = torch.linalg.inv(cov + torch.eye(z.size(1)) * 0.008)
    valid = torch.arange(4)[None, :] >= y[640:-1, :, 2]
    layer = deepcopy(m.identify[4])
    for i in range(40):
        logits = layer(hidden)
        e = logits.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
        z = scores[:, None, :] + 3 * e.transpose(1, 2)
        good = z.masked_fill(d > 3, -1e4).amax(2)
        bad = z.masked_fill(d <= 4, -1e4).amax(2)
        loss = (bad - good + 0.6).relu().sum()
        if loss.item() == 0:
            break
        grad = torch.autograd.grad(loss, layer.weight)[0]
        with torch.no_grad():
            move = grad @ inv
            length = loss.item() / (grad * move).sum().clamp(min=1e-8)
            layer.weight.sub_(move * length)
            m.identify[4] = layer
            err = check(m, x[-1:], y[-1:])[0]
            print(i, err.numpy().round(2), flush=True)
            if (err < 3).all():
                ref = int((check(m, bx, by) < 3).sum())
                n = int((check(m, x[640:-1], y[640:-1])[valid] < 3).sum())
                print("prior", ref, "partial", n, flush=True)
                if ref >= 379 and n >= 496:
                    torch.save(layer.state_dict(), C + "distilled0.pt")
                    return


if __name__ == "__main__":
    torch.manual_seed(578099)
    torch.backends.nnpack.set_flags(False)
    x, y = torch.load("outputs/neural/partial-data.pt", weights_only=True, mmap=True)
    train(load(C + "reposition.pt").brain.view, x[0], y)
