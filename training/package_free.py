"""Replace only the scene-dependent front end and grasp weights of VLA2."""

import torch

from training.package_vla import weights

if __name__ == "__main__":
    data = weights("VLA2")
    state = data["model"]
    for k in list(state):
        if k.startswith(("eyes.cluster.", "eyes.anchors", "pick.")):
            del state[k]
    # Transfer the learned first-turn embedding for each approach family.
    # The next three history symbols for regrasp remain identical.
    old = state["turn.goal.0.weight"].clone()
    old[:3] = old[[2, 1, 0]]
    state["turn.goal.0.weight"] = old
    import sys

    raised = "--raised" in sys.argv
    grasp = weights("F09" if raised else "F05")
    for prefix, part in [
        ("pick", grasp["pick"]),
        ("reach", grasp["reach"]),
        ("segment", weights("F04")),
    ]:
        state.update({prefix + "." + k: v for k, v in part.items()})
    torch.save(data, "checkpoints/VLA3R.pt" if raised else "checkpoints/VLA3.pt")
