"""Activate the touching-component perception ablation on a fixed checkpoint."""

import torch

if __name__ == "__main__":
    bundle = torch.load("checkpoints/S09.pt", weights_only=True, mmap=True)
    bundle["split_contacts"] = True
    torch.save(bundle, "checkpoints/S10.pt")
