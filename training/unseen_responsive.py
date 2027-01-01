"""Install and cross-check the learned history observer and ACT revision layer."""

import argparse

import numpy as np
import torch
from torch.nn import functional as F

from brain_act.neural import text_input
from evaluate import checksum
from library_scene import COMMANDS, ROOT
from reference_policy import ResponsiveACT, build
from reference_setup import MANIFEST
from training.kit_data import prepare
from training.unseen_grip_data import DATA, MODELS
from training.unseen_texture import read
from unseen_setup import install

DIGESTS = {
    "u78-package": "e1fefdc3e560a40510be7dd2f6fa864f0bfc092a14257b45d5236a81b4445440",
    "u96": "c982a2a56d5a0efd47d744a9c835945bc8d28620449d71c2fcc99a15fc3199ba",
    "u98": "22122134b5a7d3e740730eca5419e63e3c537e939d395dfadb4dfb7688f20d20",
}


def choices(act):
    old, k, refresh, blocked = torch.cartesian_prod(
        torch.arange(11), torch.arange(10), torch.arange(2), torch.arange(2)
    ).T
    a, b = act.revision(
        F.one_hot(old, 11)[:, :10].float(),
        F.one_hot(k, 10).float(),
        refresh[:, None].float(),
        blocked[:, None].float(),
    )
    abort = blocked.bool() & (old == 1)
    assert torch.equal(a.argmax(1), torch.where(abort, 8, k))
    assert torch.equal(b.argmax(1), torch.where(abort, 1, refresh))
    return len(a)


def playback(act):
    with np.load(DATA / "u97.npz") as f:
        ids = f["result"]
        batch = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(f[f"q{i:02d}_{m}"]) for i, m, *_ in ids], batch_first=True
        )
        old = torch.eye(10)[1:2].expand(len(ids), -1)
        sensor = act.initial()[3].expand(len(ids), -1)
        h = torch.zeros(len(ids), 1)
        trace = []
        choice = []
        for t in range(batch.shape[1]):
            u, p, q = batch[:, t].chunk(3, 1)
            previous = torch.cat([p, sensor[:, 6:]], 1)
            z, state = act.history(
                u[:, None], p[:, None], q[:, None], previous[:, 6:][None]
            )
            trace.append(z[:, 0].argmax(1))
            next_id, flag, sensor = act.feedback(
                old, u, previous, q, old, h, torch.zeros(len(ids), 3)
            )
            assert torch.equal(state[0], sensor[:, 6:])
            choice.append((next_id.argmax(-1) == 8) & (flag[:, 0] > 0))
        values = torch.stack(trace, 1)
        abort = torch.stack(choice, 1)
        for mask, (*_, jam, length, when), alert in zip(
            values, ids, abort, strict=True
        ):
            where = mask[:length].nonzero().flatten()
            assert (int(where[0]) if len(where) else -1) == when
            if jam:
                assert alert[when]
        return len(ids)


@torch.inference_mode()
def run(only):
    prepare()
    for name, digest in DIGESTS.items():
        assert checksum(MODELS / (name + ".pt")) == digest
    path = MODELS / "u99-package.pt"
    if path.exists():
        raise FileExistsError(path)
    package = read(MODELS / "u78-package.pt")
    package["core"]["resistance"] = read(MODELS / "u96.pt")
    package["core"]["revision"] = read(MODELS / "u98.pt")
    torch.save(package, path)
    print("sealed", checksum(path), flush=True)
    if only:
        return
    net = build(install(read(path), ROOT / "dogs.zip", MANIFEST))
    assert isinstance(net.act, ResponsiveACT)
    print("choices", choices(net.act), "traces", playback(net.act), flush=True)
    old = build(install(read(MODELS / "u78-package.pt"), ROOT / "dogs.zip", MANIFEST))
    for k, v in old.brain.state_dict().items():
        assert torch.equal(v, net.brain.state_dict()[k])
    random = torch.Generator().manual_seed(410431)
    x, y = old.initial(), net.initial()
    q = torch.tensor(np.load("data/closed/attention.npy", mmap_mode="r")[698:758, 7:13])
    for step in range(60):
        # Interface test. These are synthetic inputs, not an assembly rollout.
        frames = torch.randint(
            5, 250, (2, 240, 320, 3), dtype=torch.uint8, generator=random
        )
        observation = (
            text_input(COMMANDS[0]),
            frames[0],
            frames[1],
            q[step : step + 1],
        )
        a, b, c, x = old(*observation, x)
        d, e, f, y = net(*observation, y)
        assert torch.equal(a, d) and torch.equal(b, e) and torch.equal(c, f)
    print("equal brain and output pairs", len(q), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--package-only", action="store_true")
    run(p.parse_args().package_only)
