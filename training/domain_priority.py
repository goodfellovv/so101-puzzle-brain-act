"""Distill the first assembly priority into the visual clearance head."""

import torch

from brain_act.clearance import context, priorities
from brain_act.reasoning import Reasoning


@torch.no_grad()
def main():
    torch.manual_seed(900910)
    bundle = torch.load("checkpoints/S10.pt", weights_only=True, mmap=True)
    state = bundle["model"]
    teacher = Reasoning()
    teacher.load_state_dict(
        {k[7:]: v for k, v in state.items() if k.startswith("reason.")}
    )
    teacher.eval()
    net = priorities().double()
    codes = torch.cartesian_prod(torch.arange(4), torch.arange(9), torch.arange(5))
    empty = torch.zeros(4, dtype=torch.long)
    labels = torch.tensor(
        [
            teacher.at_table(torch.tensor([0, s, f]), empty, empty) == i
            for i, s, f in codes
        ]
    )
    x = context(*codes.T).double()
    # Augment a linear readout with interactions between object and request.
    # Fit the hidden layers on all possible categorical inputs, without rollout IDs.
    with torch.enable_grad():
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        targets = torch.stack([-4 * labels.double(), -4 * (~labels).double()], 1)
        for n in range(500):
            out = net(x)
            err = (targets - out).abs().max()
            if err < 0.008:
                break
            opt.zero_grad()
            (out - targets).square().mean().backward()
            opt.step()
    print(
        "first action labels",
        int(((out[:, 1] > out[:, 0]) == labels).sum()),
        "/",
        len(labels),
        "max residual",
        float(err),
    )
    if not torch.equal(out[:, 1] > out[:, 0], labels):
        raise RuntimeError("Priority transfer failed")
    state.update(
        {"clearance.priority." + k: v for k, v in net.float().state_dict().items()}
    )
    torch.save(bundle, "checkpoints/S11.pt")


if __name__ == "__main__":
    main()
