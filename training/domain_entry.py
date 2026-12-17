"""Offline initial-pose supervision and packaging for the transfer experiment."""

import argparse

import numpy as np
import torch

from brain_act.transfer import ENTRY_TICKS, Entry
from sim import Sim


def linear(layer, x, y):
    w = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
    layer.weight.copy_(torch.from_numpy(w[:-1].T))
    layer.bias.copy_(torch.from_numpy(w[-1]))


@torch.no_grad()
def main(full=False):
    entry = Entry()
    s = Sim(render=False)
    center = s.model.key(0).ctrl.copy()
    s.close()
    rng = np.random.default_rng(86491)
    x = rng.uniform(-1, 1, (1024, 6)) * [0.6, 0.24, 0.24, 0.29, 0.7, 0.5]
    x[:, 5] = abs(x[:, 5])
    x[512:] *= 0.002
    # Fit a two-class linear head with smaller motion examples near the boundary.
    x[256:512] *= 0.035
    labels = np.eye(2)[(np.arange(len(x)) < 512).astype(int)]
    entry.center.copy_(torch.as_tensor(center))
    # The near-boundary subset distinguishes a settled observation from a displaced start.
    linear(entry.select, abs(x[256:]), labels[256:])
    decision = entry.select(torch.from_numpy(abs(x))).argmax(1).numpy()
    if (decision != labels.argmax(1)).mean() >= 0.03:
        raise RuntimeError("Too many errors selecting the initial observation pose")
    t = np.minimum(1, np.arange(1, ENTRY_TICKS + 1) / (ENTRY_TICKS - 7))
    paths = center + x[:, None, :] * (1 - 3 * t**2 + 2 * t**3)[None, :, None]
    linear(entry.motion, center + x, paths.reshape(len(paths), -1))
    d = np.load("checkpoints/S05.npz" if full else "checkpoints/S02.npz")
    entry.mount.weight.copy_(torch.from_numpy(d["w"].T))
    entry.mount.bias.copy_(torch.from_numpy(d["b"]))
    state = torch.load("checkpoints/VLA3R.pt", weights_only=True, mmap=True)
    state["model"].update({"entry." + k: v for k, v in entry.state_dict().items()})
    torch.save(state, "checkpoints/S05.pt" if full else "checkpoints/S03.pt")
    print("entry packaged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    main(parser.parse_args().full)
