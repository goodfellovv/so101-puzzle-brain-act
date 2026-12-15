"""Transfer LeRobot ACT attention and FFN. Distill directly into joint space."""

import hashlib
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from brain_act.chunks import expand, release_features, turn_features
from brain_act.skill_act import BLOCK, SPECS, SkillACT

SOURCE = "goodfellovv/so101-puzzle-act"
REV = "51a43735b7b720f169f35148047cda3aa4b93443"
FILES = [
    (
        "checkpoints/pickup",
        "8cd059d256333b314b9e20b0b0717cb4e522582ebfd95d02e81c7821a7010b30",
    ),
    (
        "bottom-54181353/checkpoints/assembly",
        "e155b4b2ec508b7e377ae57d89d99a7f4dc48733cd31ad19c354b879a2516890",
    ),
]


def transfer(model, index):
    name, digest = FILES[int(index != 0)]
    suffix = f"outputs/assembly/{name}/model.safetensors"
    path = Path("outputs/git-inspect/so101-puzzle") / suffix
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(SOURCE, "fruit-842017/" + suffix, revision=REV))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with safe_open(str(path), framework="pt") as f:
        for module, prefix in [
            (model.decoder, "model.decoder.layers.0."),
            (model.norm, "model.decoder.norm."),
        ]:
            module.load_state_dict(
                {k: f.get_tensor(prefix + k) for k in module.state_dict()}
            )
        pos = f.get_tensor("model.decoder_pos_embed.weight")
        queries = F.interpolate(
            pos.T[None], model.steps, mode="linear", align_corners=True
        )
        model.queries.data.copy_(queries.transpose(1, 2))
    print(
        "transferred",
        name,
        digest,
        "query RMS",
        model.queries.square().mean().sqrt().item(),
    )


def teacher(index, w, goal, x):
    if index == 0:
        (m,) = goal
        if m == 16:
            y = np.einsum("bi,itj->btj", np.c_[np.ones(len(x)), x], w["recover"])
            return np.pad(y, ((0, 0), (0, 145 - y.shape[1]), (0, 0)), mode="edge")
        return np.einsum("bi,itj->btj", expand(x[:, :3]), w["pick"][m])
    if index == 1:
        m, mode = goal
        a = np.stack([turn_features(m, 9 if m < 16 else m - 17, v) for v in x[:, 0]])
        return np.einsum("bi,itj->btj", a, w[f"flip{mode - 1}"])
    cell, last, rot = goal
    a = np.stack([release_features(last - 1, [0, v]) for v in x[:, 0]])
    return np.einsum("bi,itj->btj", a, w[f"release{cell}_{rot - 1}"])


def train(index, w):
    torch.manual_seed(86100 + index)
    rng = np.random.default_rng(86100 + index)
    length, factors, dim, _ = SPECS[index]
    net = SkillACT(index)
    transfer(net, index)
    goals = torch.tensor(list(itertools.product(*map(range, factors))))
    # Shared randomised design per channel. Oversample independent inputs for
    # stable calibration, including rare angles and failed grasps.
    x = rng.uniform(-1, 1, (320 if index == 0 else 48, dim))
    if index == 0:
        x[:160, 3:] = 0
        x[160:, 3:] *= 2.2
    else:
        x *= 3.2 if index == 1 else 4
    y = np.stack([teacher(index, w, g, x) for g in goals.tolist()])
    np.savez_compressed(
        f"data/hierarchy/motor{index}.npz", goal=goals.numpy(), x=x, y=y.astype("f")
    )
    yy = torch.tensor(y, dtype=torch.float32)
    # First learn temporal decoding of the skill for diverse subgoals. The
    # calibration below refits the final layer for contact-sensitive precision.
    head = nn.Linear(net.expand.out_features, BLOCK * 6)
    with torch.no_grad():
        net.embed.weight.mul_(0.22)
        net.embed.bias.uniform_(-0.5, 0.5)
    opt = torch.optim.AdamW(
        [
            {"params": net.decoder.parameters(), "lr": 0.00015},
            {
                "params": [
                    net.queries,
                    net.context,
                    *net.goal.parameters(),
                    *net.norm.parameters(),
                    *net.expand.parameters(),
                    *head.parameters(),
                ],
                "lr": 0.002,
            },
        ]
    )
    for step in range(48):
        ids = torch.randperm(len(goals))[:12]
        z = net.decode(goals[ids])
        output = head(z).reshape(len(ids), -1, 6)[:, :length]
        loss = F.smooth_l1_loss(output, yy[ids].mean(1), beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    # Kronecker least squares over the neural temporal and sensory embeddings.
    # Both embeddings and the head are required at execution.
    net.eval().double()
    with torch.no_grad():
        z = net.decode(goals).flatten(0, 1)
        sensors = net.sense(torch.tensor(x))

        def inverse(a):
            u, s, v = torch.linalg.svd(a, full_matrices=False)
            print("shape / condition", a.shape, float(s[0] / s[-1]))
            return (v.T * (s / (s * s + 1e-22))) @ u.T

        target = F.pad(torch.from_numpy(y), (0, 0, 0, net.steps * BLOCK - length))
        target = (
            target.reshape(len(goals), len(x), net.steps, -1)
            .transpose(1, 2)
            .flatten(0, 1)
        )
        proj = target.transpose(1, 2) @ inverse(sensors).T
        beta = inverse(z) @ proj.flatten(1)
        net.control.weight.copy_(
            beta.reshape(len(beta), -1, len(sensors[0])).transpose(0, 1)
        )
        torch.save(net.state_dict(), f"checkpoints/H11-{index}.pt")
        err = []
        for goal in goals:
            fresh = rng.uniform(-1, 1, (10, dim)) * (1 if index == 0 else 2.8)
            if index == 0 and goal[0] != 16:
                fresh[:, 3:] = 0
            pred = net(goal[None].expand(len(fresh), -1), torch.from_numpy(fresh))
            err.append(np.abs(pred.numpy() - teacher(index, w, goal.tolist(), fresh)))
        print("held-out joint error median p99 max", np.percentile(err, [50, 99, 100]))
        if np.max(err) > 0.003:
            raise ArithmeticError("unstable motor")


if __name__ == "__main__":
    w = dict(np.load("checkpoints/T10.npz"))
    for i in range(3):
        train(i, w)
