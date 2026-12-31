"""Locate recognition errors on separate K01 component validation images."""

import argparse

import torch
from torch.nn import functional as F

from brain_act.catalogue import VisibleAttention
from brain_act.kit import load
from training.kit_data import OUT, dataset, prepare
from training.neural_priority import SITES


@torch.inference_mode()
def main():
    prepare()
    net = load(OUT / "k10.pt").brain
    parser = argparse.ArgumentParser()
    parser.add_argument("--brain", default="candidate")
    state = torch.load(
        OUT / (parser.parse_args().brain + "-brain.pt"), weights_only=True
    )
    if "view.appearance.visible.0.weight" in state:
        net.view.appearance = VisibleAttention()
    net.load_state_dict(state)
    raw, y = dataset("dev")
    features = []
    for a in raw[:, 0].split(8):
        features.append(net.view.retrieve((a.float() / 255 - 0.55) * 3))
    _, ix, h, idn, _ = (torch.cat(z) for z in zip(*features, strict=True))
    truth = y[:, :, 4].long()
    num, _ = net.inventory(h, idn)
    hit = (num.flatten(1) > 0) == F.one_hot(truth, 8).amax(1).bool()
    xy = SITES[ix] + h[:, :, 1:3] * 0.008
    dist = (
        torch.cdist(y[:, :, :2], xy, compute_mode="donot_use_mm_for_euclid_dist") * 1000
    )
    prob = idn.flatten(2).softmax(-1).unflatten(-1, (8, 24)).sum(-1)
    print(
        "errors by body", hit.logical_not().sum(0).tolist(), "closest distances in mm"
    )
    for j, k in (~hit.all(-1, True)).nonzero():
        missing = [z for z in range(4) if not hit[j, truth[j, z]]]
        for z in missing:
            cls = truth[j, z]
            best = dist[j, z].argmin()
            peak = dist[j, z, :4].argmin()
            print(
                int(j),
                "identity",
                int(cls),
                "face",
                int(y[j, z, 2]),
                "xy",
                (y[j, z, :2] * 1000).round().long().tolist(),
                "nearest",
                round(float(dist[j, z, best]), 2),
                "peak",
                round(float(dist[j, z, peak]), 2),
                "choice",
                int(prob[j, peak].argmax()),
                "peak probability",
                round(float(prob[j, peak, cls]), 3),
                "best",
                round(float(prob[j, :, cls].max()), 3),
                "strongest alternate",
                int(prob[j, best].argmax()),
            )
    print(
        "coverage",
        int((dist.amin(2) < 3).sum()),
        int((dist[:, :, :4].amin(2) < 3).sum()),
    )


if __name__ == "__main__":
    main()
