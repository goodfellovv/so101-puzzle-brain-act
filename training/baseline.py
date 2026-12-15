"""Small CPU pilot. Cache frozen paired DINO features at skill boundaries."""

import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from expert.expert import set_state
from expert.kinematics import has_grasp
from sim import CUBES, Sim
from task import COMMANDS, GOALS, Goal, score, top_face
from training.demonstrations import LENGTHS, clean


def features():
    from transformers import Dinov2Model

    encoder = Dinov2Model.from_pretrained("downloads/dino").eval()
    for ep in itertools.islice(clean(), 36):
        dest = Path("data/baseline") / (ep["name"] + ".pt")
        if dest.exists():
            continue
        with np.load(dest.with_suffix(".npz")) as file, torch.no_grad():
            rgb = (
                torch.tensor(file["rgb"]).flatten(0, 1).permute(0, 3, 1, 2).float()
                / 255
            )
            x = (
                rgb - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
            h = torch.cat([encoder(v).last_hidden_state[:, 0] for v in x.split(8)])
            torch.save(h.reshape(-1, 2, 384), dest)
        print(dest)


class ACT(nn.Module):
    """Deterministic ACT variant. Parallel queries decode nonoverlapping 12-tick blocks."""

    def __init__(self, length, d):
        super().__init__()
        self.length = length
        self.queries = nn.Parameter(torch.randn(1, (length + 11) // 12, d))
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, 4, 2 * d, 0.0, batch_first=True), 1
        )
        self.head = nn.Linear(d, 12 * 6)

    def forward(self, memory):
        z = self.decoder(self.queries.expand(len(memory), -1, -1), memory)
        return self.head(z).reshape(len(z), -1, 6)[:, : self.length]


class Pilot(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.vision = nn.Linear(384, d)
        self.proprio = nn.Linear(6, d)
        self.lang = nn.Embedding(6, d)
        self.pos = nn.Parameter(torch.randn(1, 4, d))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, d * 2, 0.0, batch_first=True), 2
        )
        self.gru = nn.GRU(d, d, batch_first=True)
        self.intent = nn.Linear(d, 4 + 5)
        self.goal = nn.Embedding(5, d)
        self.act = nn.ModuleList(ACT(n, d) for n in LENGTHS)

    def forward(self, rgb, q, cmd):
        b, t = cmd.shape
        x = torch.cat(
            (
                self.vision(rgb),
                self.proprio(q).unsqueeze(2),
                self.lang(cmd).unsqueeze(2),
            ),
            2,
        )
        y = self.encoder(x.flatten(0, 1) + self.pos)
        mem, _ = self.gru(y[:, 2].reshape(b, t, -1))
        z = mem.flatten(0, 1)
        return self.intent(z), torch.cat((y, z[:, None]), 1)


def train():
    torch.manual_seed(21)
    eps = list(itertools.islice(clean(), 36))
    width = max(len(e["steps"]) for e in eps)
    images = torch.zeros(len(eps), width, 2, 384)
    joints = torch.zeros(len(eps), width, 6)
    text = torch.zeros(len(eps), width, dtype=torch.long)
    labels = torch.full((len(eps), width, 2), -100, dtype=torch.long)
    actions = torch.zeros(len(eps), width, 396, 6)
    for i, e in enumerate(eps):
        n = len(e["steps"])
        images[i, :n] = torch.load(
            "data/baseline/" + e["name"] + ".pt", weights_only=True
        )
        text[i] = list(COMMANDS.values()).index(e["command"])
        for j, (t, s, c) in enumerate(e["steps"]):
            labels[i, j] = torch.tensor([s, c])
            joints[i, j] = torch.tensor(e["q"][min(t, len(e["q"]) - 1), :6])
            if s != 3:
                actions[i, j, : LENGTHS[s]] = torch.tensor(e["a"][t : t + LENGTHS[s]])
    model = Pilot()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(241):
        idx = 4 + torch.randperm(len(eps) - 4)[:6]
        choices, x = model(images[idx], joints[idx], text[idx])
        y = labels[idx].flatten(0, 1)
        loss = F.cross_entropy(choices[:, :4], y[:, 0]) + F.cross_entropy(
            choices[:, 4:], y[:, 1]
        )
        for skill, act in enumerate(model.act):
            rows = y[:, 0] == skill
            if rows.any():
                memory = torch.cat((x[rows], model.goal(y[rows, 1])[:, None]), 1)
                pred = act(memory)
                loss = (
                    loss
                    + F.l1_loss(pred, actions[idx].flatten(0, 1)[rows, : act.length])
                    * 3
                )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in [60, 120, 240]:
            with torch.no_grad():
                logits, _ = model(images[:4], joints[:4], text[:4])
                test = labels[:4].flatten(0, 1)
                valid = test[:, 0] >= 0
                print(
                    step,
                    "skill / goal",
                    (logits[valid, :4].argmax(1) == test[valid, 0])
                    .float()
                    .mean()
                    .item(),
                    (logits[valid, 4:].argmax(1) == test[valid, 1])
                    .float()
                    .mean()
                    .item(),
                )
            torch.save(model.state_dict(), f"checkpoints/B01-{step}.pt")
    torch.save(model.state_dict(), "checkpoints/B01.pt")
    # Isolation study only. Restore physically attained starts, supplying the skill and cube.
    env = Sim(render=False)
    hits = [0] * 3
    with torch.no_grad():
        _, x = model.eval()(images[:4], joints[:4], text[:4])
        for i, e in enumerate(eps[:4]):
            for skill, act in enumerate(model.act):
                j = next(j for j, r in enumerate(e["steps"]) if r[1] == skill)
                t, _, c = e["steps"][j]
                env.reset(e["key"])
                set_state(env, e["initial"])
                for a in e["a"][:t]:
                    env.step(a, render=False)
                cube = env.data.body(CUBES[c])
                fruit = list(COMMANDS)[int(text[i, j])]
                pred = act(
                    torch.cat((x[i * width + j], model.goal.weight[c : c + 1]))[None]
                )[0].numpy()
                for a in pred:
                    env.step(a, render=False)
                if skill == 2:
                    ok = score(env, Goal(*GOALS[fruit][c], c))["success"]
                else:
                    ok = has_grasp(env, cube) and cube.xpos[2] > 0.05
                    if skill == 1:
                        import mujoco

                        from sim import FACE_NORMALS

                        mat = np.empty(9)
                        mujoco.mju_quat2Mat(
                            mat, e["q"][t + act.length, 9 + 7 * c : 13 + 7 * c]
                        )
                        ok = ok and top_face(cube) == np.argmax(FACE_NORMALS @ mat[6:])
                hits[skill] += int(ok)
    env.close()
    print("hits per 4", hits)


if __name__ == "__main__":
    import sys

    features() if "--features" in sys.argv else train()
