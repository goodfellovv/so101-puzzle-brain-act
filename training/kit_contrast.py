"""Evaluate command contrast and duplicate identities on the very same raw image."""

import argparse

import numpy as np
import torch

from brain_act.kit import load
from brain_act.neural import EVENTS, text_input
from library_scene import COMMANDS, LibrarySim, inventory
from pixel_layout import layout
from training.closed_mount import RandomMount
from training.kit_data import OUT, frame, prepare


@torch.inference_mode()
def measure(tag, seed=3184206):
    prepare()
    net = load(OUT / f"{tag}.pt").brain
    result = np.zeros((2, 5), dtype=np.int64)
    by_count = np.zeros((5, 2), dtype=np.int64)
    s = LibrarySim()
    rig = RandomMount(s)
    try:
        for i in range(160):
            rng = np.random.default_rng([seed, i, 6719])
            duplicate = i % 2
            ids = inventory(rng, (i // 2) % 2, (i // 4) % 5)
            if duplicate:
                a, b = rng.choice(4, size=2, replace=False)
                ids[a] = ids[b]
            s.bind(ids)
            layout(s, seed, i, None)
            rig.vary(seed, i, shifted=True)
            top = frame(s, "top")
            for kit in (0, 1):
                label = 6 * kit + int(rng.integers(6))
                cmd = text_input(COMMANDS[label])
                event, goal, memory, _ = net(cmd, top, net.initial())
                truth = {int(v % 4) for v in ids if v // 4 == kit}
                n = len(truth)
                scores = memory[5][0, 6:]
                parts = set(torch.where(scores[:4] > 0.5)[0].tolist())
                count = int(scores[4:].argmax())
                stopped = EVENTS[int(event)] == "stop"
                choice = (
                    stopped
                    if n == 0
                    else (
                        not stopped
                        and int(goal[0, :4].argmax()) in truth
                        and int(goal[0, 4:10].argmax()) == label % 6
                        and int(goal[0, 24:].argmax()) == kit
                    )
                )
                correct = parts == truth and count == n and choice
                result[duplicate] += [1, count == n, parts == truth, choice, correct]
                by_count[n] += [1, correct]
    finally:
        s.close()
    print(tag, "seed", seed, "total/count/list/action/all")
    print("different", result[0].tolist(), "duplicate", result[1].tolist())
    print("by available parts [n, correct]", by_count.tolist())
    print("gate", bool(np.all(result[:, 4] >= 0.9 * result[:, 0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    measure(parser.parse_args().tag)
