"""Refit the regrasp ACT while preserving all loaded transports through centre."""

import torch
from torch.nn import functional as F

from brain_act.skill_act import BLOCK, SkillACT
from training.domain_side import distill
from training.train_turn import resize


def compact(raw):
    """Retain the contact phases at full speed. Indices refer to the S11 teacher."""

    def shorten(a, b, length):
        return torch.from_numpy(resize(raw[:, a:b].numpy(), length))

    return torch.cat(
        [
            raw[:, :142],  # three of twelve settling ticks before opening
            raw[:, 151:160],
            shorten(160, 182, 16),  # empty withdrawal
            raw[:, 186:188],
            shorten(188, 216, 21),  # empty return
            raw[:, 216:234],
            raw[:, 236:316],
        ],
        dim=1,
    )


@torch.inference_mode()
def main():
    bundle = torch.load("checkpoints/S11.pt", weights_only=True, mmap=True)
    state = bundle["model"]
    turn = SkillACT(1).double().eval()
    turn.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("turn.")})
    goals = torch.cartesian_prod(torch.tensor([0, 1, 2, 16, 17, 18]), torch.arange(3))
    z = turn.decode(goals).flatten(0, 1)
    w = turn.control.weight
    horizon = BLOCK * turn.steps
    raw = (z @ w.transpose(0, 1).flatten(1)).reshape(len(goals), horizon, -1)
    new = compact(raw)
    n = new.shape[1]
    if n != 288:
        raise RuntimeError(f"Unexpected turn length {n}")
    y = F.pad(new, (0, 0, 0, horizon - n)).reshape(len(z), -1)
    fitted = distill(z, y)
    state["turn.control.weight"] = (
        fitted.reshape(w.shape[1], w.shape[0], w.shape[2]).transpose(0, 1).contiguous()
    )
    bundle["turn_length"] = n
    print("turn duration", n, "predictions", len(goals))
    torch.save(bundle, "checkpoints/S15.pt")


if __name__ == "__main__":
    main()
