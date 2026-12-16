import torch

from brain_act.free_vision import segmenter
from brain_act.vla import load
from training.free_vision import check

if __name__ == "__main__":
    net = segmenter()
    net.load_state_dict(torch.load("checkpoints/F04.pt", weights_only=True))
    check(net, load("checkpoints/VLA2.pt").eyes)
