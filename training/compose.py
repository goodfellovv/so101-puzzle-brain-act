"""Create a self-contained hierarchy. No teacher checkpoint needed for inference."""

import torch

from brain_act.hierarchy import Hierarchy


def compose(name="H14"):
    actor = Hierarchy().eval()
    for module, path in [
        (actor.eyes, "H12"),
        (actor.brain, "H13"),
        (actor.pick, "H11-0"),
        (actor.turn, "H11-1"),
        (actor.place, "H11-2"),
    ]:
        module.load_state_dict(torch.load(f"checkpoints/{path}.pt", weights_only=True))
        print(path, sum(p.numel() for p in module.parameters()))
    torch.save(actor.state_dict(), f"checkpoints/{name}.pt")


if __name__ == "__main__":
    compose()
