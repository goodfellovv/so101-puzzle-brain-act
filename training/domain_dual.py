"""Re-use the dual-render regression fitted before either tabletop-v1 acceptance."""

import numpy as np
import torch


def main():
    bundle = torch.load("checkpoints/S17.pt", mmap=True, weights_only=True)
    state = bundle["model"]
    with np.load("checkpoints/S05.npz") as fit:
        for key, value in [("weight", fit["w"].T), ("bias", fit["b"])]:
            k = f"entry.mount.{key}"
            if value.shape != state[k].shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid calibration tensor {key}")
            state[k] = torch.as_tensor(value.copy(), dtype=state[k].dtype)
    torch.save(bundle, "checkpoints/S19.pt")


if __name__ == "__main__":
    main()
