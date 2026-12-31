"""Balance rare in-hand rotations using print-to-wrist features and D040 only."""

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.kit import load
from evaluate import checksum
from library_scene import ROOT
from training.kit_cycles import SEED, VARIANTS, bench, mapping
from training.kit_data import OUT, prepare
from training.trio_reference import PrintReader, prints, rotate


def observations(test):
    xs, ys = [], []
    for key in ("held", "dogs-held"):
        x, _, y = torch.load(ROOT / f"{key}-{int(test)}.pt", weights_only=True)
        xs.append(x)
        ys.append(y.long())
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def rendered():
    m = PrintReader()
    m.load_state_dict(torch.load(OUT / "k44.pt", weights_only=True))
    printed = torch.cat([prints(i) for i in range(3)])
    images = rotate(printed, int(m.direction)).flatten(2)
    return (images @ m.align.softmax(-1).T).reshape(
        -1, 3, 14, 14
    ), m.reliability.sigmoid().reshape(1, 1, 14, 14)


def batch(x, target, images, trust, size=144):
    # Half of every batch is uniform over the 288 combinations. Outside the
    # most informative region keep real training views of the gripper.
    n = size // 2
    idx = torch.randint(len(target), (size,))
    first = torch.randint(len(images), (n,))
    rgb = x[idx, :588].reshape(-1, 3, 14, 14)
    rgb[:n] += trust * (images[first] - rgb[:n])
    label = target[idx, 0]
    label[:n] = first % 24
    affine = torch.eye(2, 3)[None].repeat(size, 1, 1)
    affine[:, :, 2] = torch.randn(size, 2).clamp(-2, 2) * 0.037
    moving = F.affine_grid(affine, rgb.shape, align_corners=False)
    rgb = F.grid_sample(rgb, moving, padding_mode="border", align_corners=False)
    rgb = rgb * (1 + 0.07 * torch.randn(size, 1, 1, 1)) + 0.04 * torch.randn(
        size, 3, 1, 1
    )
    rgb = (rgb + 0.015 * torch.randn_like(rgb)).clamp(-1, 1)
    return torch.cat([rgb, 2 * (rgb - rgb.mean(1, True))], 1).flatten(1), label


class Check:
    def __init__(self, act):
        self.policy = mapping(act)
        x, y = observations(True)
        rng = np.random.default_rng(SEED)
        self.groups = []
        for kit in range(3):
            use = y[:, 2] // 4 == kit
            part, answer = y[use, 2].numpy() % 4, y[use, 0].numpy()
            samples = np.full((4, 24, VARIANTS), -1)
            for k, pose in np.ndindex(4, 24):
                ids = np.flatnonzero((part == k) & (answer == pose))
                if len(ids):
                    samples[k, pose] = rng.choice(ids, size=VARIANTS)
            self.groups.append((x[use], answer, samples, y[use, 2]))

    @torch.no_grad()
    def __call__(self, reader, *, conditioned=False):
        errors, cycles, wrong, late = [], [], [], []
        for x, y, draws, identity in self.groups:
            logits = reader(x, identity) if conditioned else reader(x)
            pred = logits.argmax(-1).numpy()
            errors.append(int((pred != y).sum()))
            score = bench(self.policy, np.where(draws < 0, -1, pred[draws]))
            cycles.append(score["cycle"])
            wrong.append(score["wrong_release"])
            late.append(score["over_budget"])
        print(
            "read", errors, "cycles", cycles, "wrong", wrong, "late", late, flush=True
        )
        good = (
            sum(errors) <= 6
            and sum(cycles) <= 100
            and sum(wrong) <= 12
            and not sum(late)
        )
        return good, (
            int(good),
            -sum(cycles) - 3 * sum(wrong) - sum(late),
            -sum(errors),
        )


def train():
    prepare()
    torch.manual_seed(361491)
    model = load(OUT / "k39.pt")
    reader = model.act.contact.read
    check = Check(model.act)
    train_data = (*observations(False), *rendered())
    opt = torch.optim.AdamW(reader.parameters(), lr=0.00055)
    best, last = None, 0
    destination = OUT / "k61.pt"
    if destination.exists():
        raise FileExistsError(destination)
    for step in range(1201):
        if step % 50 == 0:
            print("update", step, end=" ")
            good, score = check(reader)
            if best is None or score > best:
                best, last = score, step
                torch.save(model.state_dict(), destination)
            if good or step - last >= 300 or step == 1200:
                break
        obs, y = batch(*train_data)
        loss = F.cross_entropy(reader(obs), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("best step", last, "gate", bool(best[0]), checksum(destination), flush=True)
    check(load(destination).act.contact.read)


if __name__ == "__main__":
    train()
