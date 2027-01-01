"""Train the inventory MLP using initial observations from the refined CNN."""

import hashlib

import torch
from torch.nn import functional as F

from contrast_policy import ContrastHead
from training.unseen_contrast import MODELS, groups, metric, read, sample


def train():
    torch.manual_seed(378845)
    torch.set_num_threads(1)
    torch.backends.nnpack.set_flags(False)
    m = ContrastHead()
    state = read(MODELS / "u18.pt")
    m.load_state_dict(state)
    validation = groups(True, "u20")
    training = groups(False, "u20")
    dest = MODELS / "u20.pt"
    if dest.exists():
        raise FileExistsError(dest)
    print("U18 + finer attention", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0016)
    best, last = None, 0
    for i in range(701):
        if i % 25 == 0:
            scores = metric(m, validation)
            total = sum(x[0] for x in scores)
            full = sum(x[1] for x in scores)
            if i == 0:
                baseline = (total, full)
            gain, more = total - baseline[0], full - baseline[1]
            passed = (
                total >= 1758 and full >= 211 and scores[2][0] >= 0.97 * scores[2][2]
            )
            key = (int(passed), gain + more * 2)
            print(i, scores, "gain", gain, more, "pass", passed, flush=True)
            if best is None or key > best:
                last, best = i, key
                torch.save(m.state_dict(), dest)
            if (
                i - last >= 150
                or i >= 700
                or (passed and all(r[0] >= 0.985 * r[2] for r in scores))
            ):
                break
        if i in (200, 400):
            opt.param_groups[0]["lr"] *= 0.45
        x, y = sample(training)
        pred, n = m.decode(x)
        present = F.binary_cross_entropy_with_logits(
            pred, y, pos_weight=torch.tensor(1.7)
        )
        counts = F.cross_entropy(n.flatten(0, 1), y.sum(-1).long().flatten())
        loss = present + 0.55 * counts
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
    print("chosen", last, best, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    train()
