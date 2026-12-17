"""Re-observe the held cube at the end of transport before lowering it."""

import torch
from torch.nn.functional import one_hot

from brain_act.side import SidePlace


@torch.inference_mode()
def run():
    bundle = torch.load("checkpoints/S12.pt", weights_only=True, mmap=True)
    state = bundle["model"]
    place = SidePlace().double().eval()
    place.load_state_dict(
        {k[6:]: v for k, v in state.items() if k.startswith("place.")}
    )
    goals = torch.cartesian_prod(torch.arange(4), torch.arange(3), torch.arange(3))
    approach = place.approach(place.decode(goals)[:, 0]).reshape(-1, 28, 6)
    poses = approach[:, [0, -1]].reshape(-1, 6)
    labels = torch.arange(2).repeat(len(goals))
    generator = torch.Generator().manual_seed(971702)

    def inputs(repeats):
        q = poses.repeat(repeats, 1)
        q += torch.randn(q.shape, generator=generator, dtype=q.dtype) * 0.035
        q[:, 5] = torch.rand(len(q), generator=generator, dtype=q.dtype) * 0.16 + 0.21
        return torch.cat([q, torch.ones_like(q[:, :1])], 1), labels.repeat(repeats)

    x, y = inputs(24)
    beta = torch.linalg.lstsq(x, one_hot(y, 2).double()).solution.T.contiguous()
    state["place.phase.weight"] = beta[:, :-1].contiguous()
    state["place.phase.bias"] = beta[:, -1].contiguous()
    x, y = inputs(4)
    predicted = (x @ beta.T).argmax(1)
    print("action phase correct", int((predicted == y).sum()), "/", len(y))
    if not torch.equal(predicted, y):
        raise ValueError("Phase selection failed")
    torch.save(bundle, "checkpoints/S14.pt")


if __name__ == "__main__":
    run()
