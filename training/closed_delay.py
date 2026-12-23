"""Simulate drive outages for development only. No injected control during evaluation."""

import torch

from brain_act.floating import load
from brain_act.neural import EVENTS, text_input
from floating_scene import remove_tape
from neural_trial import observe
from pixel_render import PixelSim
from sim import CUBES
from task import COMMANDS
from training.auto_reference import held, scene, step
from training.closed_data import OUT, RandomMount, prepare


@torch.inference_mode()
def run(name_model="watch"):
    prepare()
    net = load(OUT / f"{name_model}.pt")
    s = PixelSim()
    remove_tape(s)
    rig = RandomMount(s)
    seed = 675531
    wins = 0
    try:
        for i in range(4):
            scene(s, rig, seed, i)
            rig.vary(seed, i, shifted=i % 2 == 0)
            cmd = text_input(list(COMMANDS.values())[i])
            state = net.initial()
            start = 65 + i % 2 * 9
            end = start + (15 if i < 2 else 67)
            retries = []
            prev = -1
            hold = False
            for tick in range(430):
                top, wrist, q = observe(s)
                event, goal, u, state = net(cmd, top, wrist, q, state)
                name = EVENTS[event.item()]
                option = int(state[1][0].argmax())
                if tick == 0:
                    first = goal
                    piece = int(goal[0, :4].argmax())
                    origin = s.data.body(CUBES[piece]).xpos.copy()
                if name != "continue" or prev != option:
                    print(
                        "test",
                        i,
                        tick,
                        name,
                        "action",
                        option,
                        "offline",
                        start <= tick < end,
                        flush=True,
                    )
                prev = option
                if tick and name != "continue":
                    retries.append((tick, name, torch.equal(goal, first)))
                if option in (2, 3, 4):
                    hold, _ = held(s, piece, origin)
                    break
                if start <= tick < end:
                    s.advance(telemetry=False)
                else:
                    step(s, u)
            ok = bool(hold) and (
                not retries
                if i < 2
                else len(retries) == 1
                and start < retries[0][0] < end
                and retries[0][1:] == ("retry", True)
            )
            wins += int(ok)
            print(
                "outage",
                end - start,
                "held",
                bool(hold),
                "interruptions",
                retries,
                "success",
                ok,
                "total",
                wins,
                "of",
                i + 1,
                flush=True,
            )
            if i + 1 - wins >= 2:
                break
    finally:
        s.close()


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
