"""Reproduce the unrelated scenes and evaluate neural set matching on new prints."""

import argparse
from pathlib import Path

import torch

from brain_act.detail import ContrastHead
from brain_act.fragment import FragmentReadout
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_consider_check import extract, render
from training.unseen_fragment import baseline_weights
from training.unseen_grip_data import MODELS
from training.unseen_membership_check import FRESH
from training.unseen_similar import inputs, measure
from training.unseen_texture import read

FROZEN = "f1724bdb02978e251847b948a3f90e7c220297202d5c3a4cf789b33b79439edb"
CONFIG = {**FRESH, "dest": Path("outputs/unseen/u136")}


@torch.inference_mode()
def review(fresh):
    prepare()
    assert checksum(MODELS / "u132.pt") == FROZEN
    head = ContrastHead()
    head.load_state_dict(baseline_weights())
    model = FragmentReadout()
    model.load_state_dict(read(MODELS / "u132.pt"))
    group = ("u136", 0, 0, 8) if fresh else ("u91", 0, 0, 12)
    data = inputs(group)
    a = measure(head, None, data)
    b = measure(head, model, data)
    print("errors, by count, false full, missing", a, b, flush=True)
    if fresh:
        ok = b[0] <= 0.95 * a[0] and b[2] <= a[2] and b[1][4] <= a[1][4]
    else:
        assert (a[0], a[1][0], a[1][4], a[2], a[3]) == (67, 3, 13, 6, 44)
        ok = (
            b[0] <= 0.90 * a[0]
            and b[2] <= a[2]
            and b[1][0] <= a[1][0]
            and b[1][4] <= a[1][4]
            and b[3] <= a[3]
        )
    print("passed", ok, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["replay", "render", "extract", "check"])
    mode = p.parse_args().task
    if mode == "render":
        render(**CONFIG)
    else:
        if mode == "extract":
            extract(**CONFIG, name="u136")
        review(mode != "replay")
