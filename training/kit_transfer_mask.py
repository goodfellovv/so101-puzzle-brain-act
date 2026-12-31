"""Cross-camera transfer of the trained reliability layer, no additional tuning."""

import torch

from brain_act.catalogue import VisibleAttention
from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.kit_precision import measure


def main():
    prepare()
    net = load(OUT / "k10.pt")
    brain = torch.load(OUT / "k19-brain.pt", weights_only=True)
    view = net.act.attention
    view.load_state_dict(torch.load(OUT / "candidate-k16.pt", weights_only=True))
    m = VisibleAttention()
    m.load_state_dict(view.appearance.state_dict(), strict=False)
    m.visible.load_state_dict(
        {
            k.removeprefix("view.appearance.visible."): v
            for k, v in brain.items()
            if k.startswith("view.appearance.visible.")
        }
    )
    view.appearance = m
    raw, y = dataset("dev")
    _, ok = measure(view, raw[:, 1], y)
    print("gate", ok, flush=True)
    if ok:
        torch.save(view.state_dict(), OUT / "wrist-k20.pt")


if __name__ == "__main__":
    main()
