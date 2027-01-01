"""U18 baseline, retained for training comparisons."""

import torch

from brain_act.detail import ContrastHead, ContrastView
from reference_policy import build as reference


def build(state):
    model = reference(state)
    kits = state["grip"].size(0)
    with torch.device("meta"):
        view = ContrastView(kits)
        head = ContrastHead()
    view.load_state_dict(model.brain.view.state_dict(), assign=True)
    head.load_state_dict(state["contrast"], assign=True)
    model.brain.view = view
    model.brain.inventory = head
    return model.eval()


def load(path):
    return build(torch.load(path, weights_only=True, map_location="cpu", mmap=True))
