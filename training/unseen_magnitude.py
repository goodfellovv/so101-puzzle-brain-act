"""U66. Learn a verification logit with auxiliary metric supervision in training only."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate import checksum
from reference_policy import load
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_terminal import compare, rates
from training.unseen_texture import cache, read


def continuous(synthetic, i):
    # Recreate training labels. Mirrors placement_data.sample and kit_board.sample_board.
    seed = 47154491 if synthetic else 19601873
    rng = np.random.default_rng([seed, i])
    rng.uniform([0.188, -0.09], [0.245, 0.09])
    prob = (
        [0.40, 0.13, 0.12, 0.10, 0.10, 0.08, 0.07]
        if synthetic
        else [0.13, 0.31, 0.29, 0.13, 0.14]
    )
    state = rng.choice(len(prob), 4, p=prob)
    r = rng.uniform(0, 0.00115, 4)
    if synthetic:
        angle = rng.uniform(-np.pi, np.pi, 4)
        yaw = rng.uniform(-0.041, 0.041, 4)
        r[state == 1] = rng.uniform(0.00205, 0.006, (state == 1).sum())
        n = (state == 2).sum()
        yaw[state == 2] = rng.choice([-1, 1], n) * rng.uniform(0.105, 1.3, n)
    else:
        for code, a, b in [(1, 0.00115, 0.002), (2, 0.002, 0.004)]:
            r[state == code] = rng.uniform(a, b, (state == code).sum())
        yaw = rng.uniform(-0.070, 0.070, 4)
        n = (state == 3).sum()
        yaw[state == 3] = rng.choice([-1, 1], n) * np.deg2rad(rng.uniform(5.01, 24, n))
        angle = rng.uniform(-np.pi, np.pi, 4)
    r *= 500
    yaw = np.clip(np.rad2deg(yaw) / 5, -3, 3)
    target = np.column_stack(
        [r, yaw, np.abs(yaw), r * np.cos(angle), r * np.sin(angle)]
    )
    return state, target


def examples(items, synthetic):
    x, y = items
    labels, targets = zip(
        *(continuous(synthetic, i) for i in range(len(x) // 4)), strict=True
    )
    np.testing.assert_array_equal(y.numpy(), np.concatenate(labels))
    t = torch.from_numpy(np.concatenate(targets)).float()
    print("verified labels", len(y), flush=True)
    return x, (y < (1 if synthetic else 2)).float(), y < (3 if synthetic else 4), t


class Student(nn.Module):
    def __init__(self, base, mu, sigma):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.body = nn.Sequential(
            nn.Linear(151, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU()
        )
        self.estimate = nn.Linear(48, 7)
        self.register_buffer("mu", mu)
        self.register_buffer("sigma", sigma)

    def evaluate_all(self, x):
        return self.estimate(self.body((x - self.mu) / self.sigma))

    def forward(self, x):
        return 0.5 * (self.base(x) + self.evaluate_all(x)[..., :1])

    def loss(self, data, n, generator):
        idx = torch.randint(len(data[0]), (n,), generator=generator)
        x, y, valid, target = (a[idx] for a in data)
        values = self.evaluate_all(x)
        pred = values.mean(1)
        ce = F.binary_cross_entropy_with_logits(
            pred[:, 0], y, pos_weight=torch.tensor(2.2)
        )
        within = F.binary_cross_entropy_with_logits(pred[:, 1], valid.float())
        # The four rotated views give opposite projections of the same shift.
        z = values[..., 5:]
        proj = (
            torch.stack(
                [
                    z[:, 0, 0] - z[:, 2, 0] + z[:, 1, 1] - z[:, 3, 1],
                    z[:, 0, 1] - z[:, 2, 1] - z[:, 1, 0] + z[:, 3, 0],
                ],
                1,
            )
            / 4
        )
        aux = torch.cat([pred[:, 2:5], proj], 1)
        error = F.smooth_l1_loss(aux[valid], target[valid], beta=0.16)
        return ce + 0.17 * within + 1.6 * error

    def export(self):
        # The auxiliary outputs and all their labels stay in the training job.
        model = nn.Sequential(deepcopy(self.body), nn.Linear(48, 1))
        model[1].load_state_dict(
            {k: v[:1] for k, v in self.estimate.state_dict().items()}
        )
        return model


def run():
    prepare()
    dest = MODELS / "u66.pt"
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(32104082)
    generator = torch.Generator().manual_seed(76514125)
    brain = load(MODELS / "u22.pt").brain
    records = read(DATA / "u56.pt")
    a, b = [examples(s, bool(i)) for i, s in enumerate(records[:2])]
    head = brain.board.verify
    baseline = rates(brain, records[2:])
    print("baseline", baseline, flush=True)
    old = head.judge
    x = torch.cat([a[0], b[0]])
    student = Student(old, x.mean((0, 1)), x.std((0, 1)).clamp_min(0.08))
    head.judge = student
    opt = torch.optim.AdamW(student.parameters(), lr=0.003, weight_decay=0.015)
    best = None
    for step in range(1, 1501):
        loss = student.loss(a, 128, generator) + 0.55 * student.loss(b, 80, generator)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()
        if step in (500, 1000):
            opt.param_groups[0]["lr"] *= 0.5
        if not step % 50:
            current = rates(brain, records[2:])
            rank, passed = compare(current, baseline)
            if best is None or rank > best:
                best, last = rank, step
                torch.save(
                    {
                        "model": student.export().state_dict(),
                        "mu": student.mu,
                        "sigma": student.sigma,
                    },
                    dest,
                )
            print(
                step,
                "miss, early, absent",
                current,
                "best",
                last,
                "passed",
                passed,
                flush=True,
            )
            if passed or step - last >= 500:
                break
    print("chosen", last, checksum(dest), flush=True)
    if not passed:
        print("stopped before independent check")
        return
    with torch.no_grad():
        features = [cache(head, read(DATA / "u21c-holdout.pt"))]
        head.judge = old
        initial = rates(brain, features, True)
        head.judge = student
        final = rates(brain, features, True)
        print(
            "holdout",
            initial,
            final,
            "passed",
            compare(final, initial, True)[1],
            flush=True,
        )


if __name__ == "__main__":
    run()
