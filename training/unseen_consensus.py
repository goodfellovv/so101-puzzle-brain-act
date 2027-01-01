"""One wider neural verifier with two pretrained branches and one logit."""

import torch
from torch import nn
from torch.nn import functional as F

from brain_act.neural import LocalBoard
from evaluate import checksum
from texture_policy import TextureVerifier
from training.kit_data import prepare
from training.trio_cells import references
from training.trio_reference import prints
from training.unseen_grip_data import MODELS
from training.unseen_texture import cache, data, measure, read


def configure():
    model = TextureVerifier(LocalBoard().verify).eval()
    initial = read(MODELS / "u14.pt")["verifier"]
    initial["judge.0.weight"] = F.pad(initial["judge.0.weight"], (0, 50))
    model.load_state_dict(initial)
    return model


def combine(m):
    old = m.judge.state_dict()
    new = read(MODELS / "u21.pt")
    params = {}
    for layer in ("0", "2", "4"):
        name = layer + ".weight"
        a, b = old[name], new[name]
        if layer == "2":
            params[name] = torch.block_diag(a, b)
        elif layer == "4":
            params[name] = torch.cat([a, b], 1) * 0.5
        else:
            params[name] = torch.cat([a, b])
        name = layer + ".bias"
        a, b = old[name], new[name]
        params[name] = (a + b) * 0.5 if layer == "4" else torch.cat([a, b])
    m.judge = nn.Sequential(
        nn.Linear(201, 192), nn.SiLU(), nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1)
    )
    m.judge.load_state_dict(params)
    return m.eval()


@torch.no_grad()
def main():
    prepare()
    dest = MODELS / "u21c.pt"
    if dest.exists():
        raise FileExistsError(dest)
    m = configure()
    ref = references(torch.cat([prints(i) for i in range(3)]))
    held = [cache(m, group) for group in data(True, ref)]
    print("base", measure(m, held), flush=True)
    x = held[0][0][:64]
    a = m.classify(x)
    merged = combine(m)
    other = configure()
    other.judge.load_state_dict(read(MODELS / "u21.pt"))
    torch.testing.assert_close(
        merged.classify(x), (a + other.classify(x)) * 0.5, atol=1e-4, rtol=1e-5
    )
    score, rates = measure(merged, held)
    print("combined", rates, score, "passed", score[0] == 0, flush=True)
    if score[0] == 0:
        torch.save(merged.judge.state_dict(), dest)
        print(checksum(dest), flush=True)


if __name__ == "__main__":
    main()
