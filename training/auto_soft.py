"""Fit joint speed and visual confidence from independent training examples."""

import torch
from torch.nn import functional as F

from brain_act.autonomous import load_orient, load_release
from training.auto_reference import OUT, setup
from training.auto_release import demonstrations


@torch.no_grad()
def jaw():
    setup()
    m = load_release(OUT / "u13.pt")
    _, _, _, jumps = demonstrations(with_jaw=True)
    fit_jaw(m, jumps)
    torch.save(m.state_dict(), OUT / "u14.pt")


@torch.no_grad()
def fit_jaw(m, jumps):
    head = m.motor.speed
    n = len(jumps)
    query = torch.eye(n).repeat_interleave(128, 0)
    distance = torch.rand(len(query), 1) ** 4
    x = torch.cat((query, distance), 1)
    y = head(x)[:, 1:]
    # Match the fraction of total opening commanded by the teacher at contact.
    keep = (jumps < 1).repeat_interleave(128)
    y[keep] = torch.logit(jumps.repeat_interleave(128)[keep, None], eps=0.01)
    h = head[:2](x)
    design = torch.cat((h, torch.ones_like(distance)), 1)
    coef = torch.linalg.lstsq(
        design.double(), y.double(), driver="gelsd", rcond=1e-5
    ).solution
    head[2].weight[1].copy_(coef[:-1, 0])
    head[2].bias[1].copy_(coef[-1, 0])
    print("relative opening", jumps.numpy().round(4), flush=True)
    print(
        "predicted fraction",
        head(x).sigmoid()[:, 1].view(n, -1).mean(1).numpy().round(4),
        flush=True,
    )


def confidence():
    setup()
    m = load_orient(OUT / "u11.pt")
    classifier = m.motor.appearance
    opt = torch.optim.AdamW(classifier.parameters(), lr=0.06)
    for k in range(1200):
        v = torch.rand(512, 1)
        bg = torch.rand(512, 2)
        x = torch.cat((v, (1 - v) * bg / bg.sum(1, True)), 1)
        failed = (v[:, 0] > 0.77).long()
        loss = F.cross_entropy(classifier(x), failed)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (k + 1) % 100 == 0:
            with torch.no_grad():
                correct = int((classifier(x).argmax(1) == failed).sum())
                if correct >= 510:
                    break
    with torch.no_grad():
        print("examples correct", correct, "/512 after", k + 1, "updates", flush=True)
        for v in torch.arange(0, 1.01, 0.1):
            x = torch.tensor([[v, (1 - v) / 2, (1 - v) / 2]])
            print(
                "class confidence",
                round(float(v), 1),
                "prediction",
                classifier(x).softmax(1).numpy().round(6),
                flush=True,
            )
    torch.save(m.state_dict(), OUT / "u15.pt")


if __name__ == "__main__":
    jaw()
    confidence()
