"""Offline training for the pre-assembly pick-and-park ACT head."""

import argparse

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.clearance import Clearance
from brain_act.skill_act import SkillACT
from expert.expert import AssemblyExpert
from sim import Sim
from task import Goal
from training.fit_motors import joint_labels, pick_label

# The destination list is used only for training. Runtime predicts the score
# and the motor response of each slot without consulting target coordinates.
SPOTS = np.array([[0.15, -0.112], [0.15, 0.112], [0.232, -0.114], [0.232, 0.114]])


def scene(net):
    rng = np.random.default_rng(900247)
    x = torch.from_numpy(rng.uniform([0.090, -0.15], [0.325, 0.15], (16000, 2))).float()
    # Joint supervision for proximity to the assembly area and clearance from
    # every candidate destination. All training points are synthetic.
    d = ((x - x.new_tensor([0.233, 0])) / x.new_tensor([0.075, 0.078])).abs().amax(1)
    margin = torch.cdist(x, torch.tensor(SPOTS, dtype=x.dtype))
    y = torch.cat([(1 - d[:, None]), margin * 10], 1)
    z = (x - x.new_tensor([0.20, 0])) * 10
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(600):
        j = torch.randint(0, 15000, (384,))
        pred = net(z[j])
        loss = F.smooth_l1_loss(pred, y[j], beta=0.02)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = net(z[15000:])
        print(
            "held-out obstruction labels correct /1000",
            int(((pred[:, 0] > 0) == (y[15000:, 0] > 0)).sum()),
        )


def drop_targets():
    s = Sim(render=False)
    s.reset("scatter_0")
    e = AssemblyExpert(s, Goal(0, 0, 0, 0))
    targets = []
    try:
        for xy in SPOTS:
            theta = np.arctan2(*(xy - e.pivot)[::-1])
            target = pick_label(e, xy, theta, 0, False)
            if target is None:
                raise ValueError(f"No demonstration for {xy}")
            targets.append(target)
    finally:
        s.close()
    return targets


def place(start, t, home):
    # Demonstrations move an already grasped piece to an unoccupied position
    # without changing its upper face. Reopen slowly and withdraw vertically.
    lifts = joint_labels(start, (t[135], 25), (t[111], 23), (t[90], 21), (t[69], 22))
    release = np.linspace(t[69], t[47], 16)
    away = joint_labels(t[47], (t[29], 17), (home, 29), (home, 7))
    return np.concatenate([lifts, release, away])


@torch.inference_mode()
def fit(net, weights):
    pick = SkillACT(0).double().eval()
    pick.load_state_dict(
        {k[5:]: v for k, v in weights.items() if k.startswith("pick.")}
    )
    z = pick.decode(torch.tensor([[0], [1], [2]])).flatten(0, 1)
    targets = drop_targets()
    home = weights["entry.center"].numpy()
    coeff = []
    rng = np.random.default_rng(901120)
    data = []
    for region, mode in enumerate((0, 2, 3)):
        f = np.load(
            "data/vla3/" + ("raised" if mode == 0 else "pick") + str(mode) + ".npz"
        )
        x = f["x"]
        last = f["y"][:, -1]
        center, width = weights["reach.normalization"][region].numpy()
        x[:, 0] = (x[:, 0] - center) / width
        x[:, 1] = rng.uniform(-1.1, 1.1, len(x))
        xs = []
        ys = []
        for j, t in enumerate(targets):
            for h in range(0, len(last), 4):
                xs.append(np.r_[1, x[h], np.eye(4)[j]])
                ys.append(place(last[h], t, home))
        data.append((xs, ys))
        fit = np.linalg.lstsq(
            np.stack(xs), np.stack(ys).reshape(len(xs), -1), rcond=1e-10
        )[0]
        coeff.append(fit.reshape(8, 10, 96).transpose(1, 2, 0))
    beta = torch.tensor(np.vstack(coeff))
    w = torch.linalg.pinv(z, rtol=1e-12) @ beta.flatten(1)
    net.drop.weight.copy_(w.reshape(len(w), 96, 8).transpose(0, 1))
    np.savez_compressed(
        "data/transfer/clear.npz",
        x=np.stack([r[0] for r in data]),
        y=np.stack([r[1] for r in data]),
    )
    print("place demonstrations", len(data) * len(data[0][0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    torch.manual_seed(900246)
    net = Clearance()
    scene(net.scene)
    bundle = torch.load(f"checkpoints/{args.source}.pt", weights_only=True, mmap=True)
    fit(net, bundle["model"])
    bundle["model"].update({"clearance." + k: v for k, v in net.state_dict().items()})
    torch.save(bundle, "checkpoints/S07.pt")


if __name__ == "__main__":
    main()
