"""Generate and score replay examples of kits missing in the image."""

import torch

from brain_act.detail import ContrastHead
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_detail import ROOT, make
from training.unseen_foreign import cards, extract, outcomes
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


def run():
    prepare()
    net = ContrastHead()
    net.load_state_dict(read(MODELS / "u20.pt"))
    view, _ = make()
    result = []
    for group in range(8):
        out = DATA / f"u74-{group}.pt"
        if not out.exists():
            x, y, k = read(ROOT / f"k54-0-{group}.pt")
            probes = cards(1832310 + 6 * group, 6)
            batch = extract(view, x, y, k, probes, 1 + group % 2)
            torch.save(batch, out.with_suffix(".tmp.pt"))
            out.with_suffix(".tmp.pt").rename(out)
        miss = outcomes(net, read(out), 6)
        result.append(miss)
        print(group, checksum(out), miss.sum((0, 1)).tolist(), flush=True)
    total = torch.cat(result)
    assert total.shape == (768, 6, 2)
    n = int(total.any(-1).sum())
    print(
        "errors",
        total.sum((0, 1)).tolist(),
        "unique pairs",
        n,
        "passed",
        n >= 25,
        flush=True,
    )


if __name__ == "__main__":
    run()
