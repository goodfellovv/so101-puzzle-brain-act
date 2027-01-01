"""U34. Train joint object and count supervision on the existing appearance features."""

import torch
from torch.nn import functional as F

from brain_act.detail import ContrastHead
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_contrast import MODELS, groups, metric, read, sample

DEST = MODELS / "u34.pt"


def train():
    prepare()
    torch.manual_seed(42653775)
    if DEST.exists():
        raise FileExistsError(DEST)
    model = ContrastHead()
    model.load_state_dict(read(MODELS / "u20.pt"))
    dev = groups(True, "u20")
    data = groups(False, "u20")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007)
    best = None
    last = 0
    for step in range(601):
        if not step % 25:
            score = metric(model, dev)
            total = sum(v[0] for v in score)
            full = sum(v[1] for v in score)
            passed = total >= 1776 and full >= 215 and score[-1][0] >= 503
            key = (int(passed), total + 2 * full, total)
            print(
                step, score, "total", total, "full", full, "passed", passed, flush=True
            )
            if best is None or key > best:
                last, best = step, key
                torch.save(model.state_dict(), DEST)
            if passed or step - last >= 200 or step >= 600:
                break
        if step in (200, 400):
            opt.param_groups[0]["lr"] *= 0.5
        signals, labels = sample(data)
        logits, number = model.decode(signals)
        count = labels.sum(-1)
        probability = logits.sigmoid()
        predicted = probability.sum(-1)
        total_known = (predicted - count).sum(-1)
        counter = number.softmax(-1) @ torch.arange(5).float()
        focal = 0.55 + 1.8 * (probability.detach() - labels).abs()
        weight = focal * (1 + 1.5 * (count[..., None] == 4).float())
        parts = F.binary_cross_entropy_with_logits(
            logits, labels, weight=weight, pos_weight=torch.tensor(1.25)
        )
        identify = F.cross_entropy(number.flatten(0, 1), count.long().flatten())
        loss = (
            parts
            + 0.33 * identify
            + 0.075 * F.smooth_l1_loss(counter, predicted, beta=0.35)
            + 0.08
            * F.smooth_l1_loss(total_known, torch.zeros_like(total_known), beta=0.5)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
    print("chosen", last, best, checksum(DEST), flush=True)


if __name__ == "__main__":
    train()
