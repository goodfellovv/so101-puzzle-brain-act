"""Constrain updates to the identity layer with distillation on ordinary scenes."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from brain_act.neural import load
from training.neural_competition import proposals
from training.neural_dagger import check, reference
from training.neural_readout import C


def tune(m, k, x, y):
    prior = [379, 253][k]
    baseline = [496, 485][k]
    bx, by = reference(m, k)
    with torch.no_grad():
        hard, scores, d = proposals(m, x[-1:], y[-1:])
        hidden = m.identify[:4](hard)
        target = (-d.square() / 3).softmax(-1)
        ordinary = []
        for i in range(0, 320, 16):
            raw, _, _ = proposals(m, x[i : i + 16], y[i : i + 16])
            ordinary.append(m.identify[:4](raw).flatten(0, 1))
        train = torch.cat(ordinary)
        old = m.identify[4](train).softmax(-1)
    layer = deepcopy(m.identify[4])
    opt = torch.optim.AdamW(layer.parameters(), lr=0.004)
    valid = torch.arange(4)[None, :] >= y[640:-1, :, 2]
    for i in range(80):
        j = torch.randint(len(train), (1024,))
        out = layer(hidden)
        e = out.log_softmax(-1).unflatten(-1, (4, 24)).logsumexp(-1)
        z = scores[:, None, :] + 3 * e.transpose(1, 2)
        ce = F.cross_entropy(z[0] * 2, target[0])
        preserve = F.kl_div(
            layer(train[j]).log_softmax(-1), old[j], reduction="batchmean"
        )
        opt.zero_grad()
        (ce + 20 * preserve).backward()
        opt.step()
        if i in (0, 2, 4, 7, 10, 14, 19, 29, 39, 59, 79):
            m.identify[4] = layer
            hard_error = check(m, x[-1:], y[-1:])[0]
            print(k, i + 1, "development", hard_error.numpy().round(1), flush=True)
            if (hard_error < 3).all():
                ref = int((check(m, bx, by) < 3).sum())
                n = int((check(m, x[640:-1], y[640:-1])[valid] < 3).sum())
                print("prior", ref, "partial", n, flush=True)
                if ref >= prior and n >= baseline:
                    torch.save(layer.state_dict(), C + f"distilled{k}.pt")
                    return


if __name__ == "__main__":
    torch.manual_seed(599831)
    torch.backends.nnpack.set_flags(False)
    x, y = torch.load("outputs/neural/partial-data.pt", weights_only=True, mmap=True)
    net = load(C + "reposition.pt")
    for k, m in enumerate([net.brain.view, net.act.attention]):
        tune(m, k, x[k], y)
