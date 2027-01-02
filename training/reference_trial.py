"""One real physical tick per new scene, with no reset or second attempt on failure."""

import hashlib
from pathlib import Path

import numpy as np

from pixel_layout import layout
from training.closed_mount import RandomMount
from trio_scene import ALL, TrioSim, mix

SEED = 35428819
WEIGHTS = Path("checkpoints/library/k56.pt")
OUTPUT = Path("experiments/library/results/k56-first.json")


def run(
    *,
    scene=TrioSim,
    commands=ALL,
    weights=WEIGHTS,
    seed=SEED,
    output=OUTPUT,
    metadata=None,
    loader=None,
    expected_collection=2,
):
    import torch

    from brain_act.neural import EVENTS, text_input
    from evaluate import checksum, write
    from neural_trial import control_tick
    from reference_policy import load
    from training.kit_data import prepare

    prepare()
    net = (loader or load)(weights)
    env = scene()
    rows = []
    calls = []

    def record(module, args, outputs):
        calls.append((module, args, outputs))

    handles = [m.register_forward_hook(record) for m in (net.brain, net.act)]
    try:
        rig = RandomMount(env)
        bounds = env.model.actuator_ctrlrange[env._actuators].T
        for i in range(200):
            rng = np.random.default_rng([seed, i, 75631])
            ids = mix(rng, 2, i % 5)
            label = int(rng.integers(12, 18))
            env.bind(ids)
            layout(env, seed, i, None)
            rig.vary(seed, i, shifted=True)
            cmd = text_input(commands[label])
            calls.clear()
            with torch.inference_mode():
                state, result = control_tick(env, net, cmd, net.initial(), bounds)
            top, wrist, q, event, goal, raw, sent = result
            assert [v[0] for v in calls] == [net.brain, net.act]
            assert torch.equal(calls[0][1][0], cmd)
            assert torch.equal(calls[0][1][1], top.permute(2, 0, 1)[None].float() / 255)
            assert torch.equal(
                calls[1][1][0], wrist.permute(2, 0, 1)[None].float() / 255
            )
            assert torch.equal(calls[1][1][1], q) and torch.equal(calls[1][1][2], goal)
            assert torch.equal(calls[1][2][0], raw) and raw.shape == (1, 6)
            assert np.array_equal(sent, np.clip(raw[0].numpy().astype(float), *bounds))
            stop = EVENTS[event.item()] == "stop"
            if not stop:
                np.testing.assert_array_equal(sent, env.data.ctrl[env._actuators])
            inventory = state[0][5][0, 6:]
            predicted = np.flatnonzero(inventory[:4].numpy() > 0.5).tolist()
            count = int(inventory[4:].argmax())
            truth = sorted(int(v % 4) for v in ids if v // 4 == 2)
            fields = [int(p.argmax()) for p in goal[:, :22].split((4, 6, 4, 8), 1)]
            valid = (
                stop
                if not truth
                else not stop
                and fields[0] in truth
                and fields[1:] == [label % 6, 0, fields[0]]
            )
            correct = (
                valid
                and float(goal[:, 24:].max()) > 0.5
                and int(goal[:, 24:].argmax()) == expected_collection
                and predicted == truth
                and count == len(truth)
            )
            row = {
                "index": i,
                "label": label,
                "truth": truth,
                "predicted": predicted,
                "number": count,
                "event": EVENTS[event.item()],
                "goal": None if stop else fields,
                "rgb_sha256": [
                    hashlib.sha256(im.numpy()).hexdigest() for im in [top, wrist]
                ],
                "joints": q[0].tolist(),
                "output": raw[0].tolist(),
                "applied": None if stop else sent.tolist(),
                "correct": correct,
            }
            rows.append(row)
            if (i + 1) % 40 == 0:
                print(i + 1, "correct", sum(r["correct"] for r in rows), flush=True)
    finally:
        for h in handles:
            h.remove()
        env.close()
    scores = [sum(r["correct"] for r in rows if len(r["truth"]) == k) for k in range(5)]
    report = {
        "seed": seed,
        "weights": checksum(weights),
        "per_count": scores,
        "correct": sum(scores),
        "gate": sum(scores) >= 192 and scores[4] >= 39,
    }
    if metadata is not None:
        report["reference"] = metadata
    print(report, flush=True)
    write(output, dict(report, trials=rows))


if __name__ == "__main__":
    run()
