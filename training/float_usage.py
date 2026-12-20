"""Enumerate the complete discrete contact-to-write interface of a frozen policy."""

import torch

from brain_act.floating import load


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    m = load("checkpoints/float/f26.pt").act
    c, k = torch.cartesian_prod(torch.arange(4), torch.arange(24)).T
    for p in range(4):
        prev = torch.eye(4)[p].expand(len(k), -1)
        mode = m.contact.motor(
            torch.cat([torch.eye(4)[c], torch.eye(24)[k], prev], 1)
        ).argmax(-1)
        e = torch.eye(7)[4].expand(len(k), -1)
        writes = m.core.write(
            torch.cat([e, torch.eye(6)[mode], torch.eye(8)[c]], 1)
        ).argmax(-1)
        print(
            "previous",
            p,
            "states",
            len(k),
            "placement",
            int((mode >= 3).sum()),
            "write shift",
            int((writes == 4).sum()),
        )
        assert torch.equal(mode >= 3, writes == 4)


if __name__ == "__main__":
    run()
