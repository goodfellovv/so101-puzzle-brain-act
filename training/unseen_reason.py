"""Audit whether the verification representation separates physically distinct errors."""

import torch

from brain_act.reliability import Relations
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read


@torch.inference_mode()
def run():
    prepare()
    path = MODELS / "u69.pt"
    assert (
        checksum(path)
        == "04c9bc992a6a2c21fd9185d763c0a1437b2ca7dece7010f695053e0695050eae"
    )
    net = Relations().eval()
    net.load_state_dict(read(path))
    total = torch.zeros(4, 4, dtype=torch.long)
    for label in ["u70", "u75"]:
        hist = torch.zeros_like(total)
        for i in range(8):
            x, _, y = read(DATA / f"{label}-{i:02}.pt")
            out = []
            for b in x.split(48):
                # The residual score has no input to the four-way prediction.
                _, h = net(b, b.new_zeros((*b.shape[:-1], 1)))
                out.append(net.classify(h).mean(1).argmax(-1))
            pred = torch.cat(out)
            assert len(pred) == y.numel() == 720
            hist += (4 * y.flatten() + pred).bincount(minlength=16).view(4, 4)
        print(label, hist.tolist())
        assert hist.sum(1).tolist() == [5040, 288, 288, 144]
        total += hist
    recall = total[1, 1] / total[1].sum()
    precision = total[1, 1] / total[:, 1].sum().clamp_min(1)
    ok = recall >= 0.8 and precision >= 0.9 and not total[3, 1]
    print(
        "overall",
        total.tolist(),
        "recall",
        recall.item(),
        "precision",
        precision.item(),
        "passed",
        bool(ok),
    )


if __name__ == "__main__":
    run()
