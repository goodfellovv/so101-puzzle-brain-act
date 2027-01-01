"""Profile an actual control sequence, including both cameras and MuJoCo dynamics."""

import cProfile
import hashlib
import pstats

import numpy as np
import torch

from brain_act.neural import text_input
from library_trial import arrange
from neural_trial import control_tick
from reference_policy import load
from reference_protocol import schedule
from training.kit_data import prepare


@torch.inference_mode()
def measure():
    prepare()
    spec = schedule()
    net = load(spec.weights)
    sim = spec.environment()
    try:
        index = 1
        task, *_ = arrange(sim, spec.seed, index, *spec.trials[index])
        cmd = text_input(task.command)
        bounds = sim.model.actuator_ctrlrange[sim._actuators].T
        state = net.initial()
        with np.load("outputs/library/k57/01.npz") as log:
            hashes = log["sha256"]
            commands = log["raw"]
        with cProfile.Profile() as profiler:
            for i in range(80):
                state, record = control_tick(sim, net, cmd, state, bounds)
                for k, frame in enumerate(record[:2]):
                    assert hashlib.sha256(frame.numpy()).hexdigest() == hashes[i, k]
                np.testing.assert_array_equal(record[5][0].numpy(), commands[i])
        print("all 80 RGB pairs and predictions equal")
        pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(18)
        pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(24)
    finally:
        sim.close()


if __name__ == "__main__":
    measure()
