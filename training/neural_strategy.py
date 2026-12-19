"""Paired grasp labels, reset memory supervision and joint training of the ACT decoder."""

import numpy as np
import torch

from brain_act.neural import ActionDecoder, Controller
from expert.expert import AssemblyExpert
from task import Goal
from training.fit_motors import joint_labels
from training.free_grasp import MODES, raised_pick
from training.neural_actions import samples, train
from training.neural_core import fit, hot
from training.neural_options import labels
from training.neural_readout import C, axes
from training.pixel_data import VIEWS


def preference(m):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(39408)
        c, p, s, ongoing = torch.cartesian_prod(
            torch.arange(4), torch.arange(5), torch.arange(3), torch.arange(2)
        ).T
        x = torch.cat(
            [hot(c, 4), hot(p, 5)[:, :4], hot(s, 3)[:, :2], ongoing[:, None]], 1
        )
        y = torch.where(ongoing.bool(), s == 1, (c == p) & (s == 0)).long()
        fit(m.preference, x, y[:, None], [2])
        r, style, j = torch.cartesian_prod(
            torch.arange(3), torch.arange(2), torch.arange(160)
        ).T
        b = (j.float() + 0.5) / 80 - 1
        x = torch.cat([hot(r, 3), hot(style, 2), b[:, None]], 1)
        y = ((style == 1) & (r != 0)).long() * (1 + (b >= 0).long())
        fit(m.route, x, y[:, None], [3], steps=1400)
        # Regression on the grip labels in each of the 160 visual categories.
        a = (torch.arange(6400, dtype=torch.double) + 0.5) / 3200 - 1
        targets = torch.stack([a + 2, a - 2], 1)
        w = targets.reshape(160, 40, 2).mean(1)
        m.variants.weight.data.copy_(w.T)
        m.variants.bias.data.zero_()
        # At this stage the first choice is independent of remaining work.
        # N30 retrains both forecast and effort on duration labels.
        v = torch.randn(4096, 30)
        option = torch.randint(2, (len(v),))
        fit(m.effort, torch.cat([v, hot(option, 2)], 1), option[:, None], [2])


def augmented(s):
    spans = axes()
    rng = np.random.default_rng(535754)
    for code, x, y in samples(s):
        if code in (2, 3):
            e = AssemblyExpert(s, Goal(0, 0, 0, 0))
            lo, hi = MODES[code][:2]
            center = (lo + hi) / 2
            slope = (
                raised_pick(e, code, center, 1.0, 0.0, True)[:145]
                - raised_pick(e, code, center, 0.0, 0.0, True)[:145]
            )
            examples = []
            for r in np.linspace(lo, hi, 25):
                for b in np.linspace(1.0, 2.0, 12):
                    for turn in [-b, b]:
                        a = labels(e, code, r, turn * np.pi / 4)
                        if a is None:
                            continue
                        theta = rng.uniform(-1.6, 1.6)
                        a += theta * slope
                        a[:30] = joint_labels(VIEWS[1], (a[29], 30))
                        examples.append(
                            ([np.interp(r, *spans[code - 1]), theta, turn, 0, 0, 0], a)
                        )
            print("additional", code, len(examples), flush=True)
            xx, yy = map(np.array, zip(*examples))
            x = np.concatenate([x, xx])
            y = np.concatenate([y, yy])
        yield code, x, y


def run():
    torch.manual_seed(34983)
    m = ActionDecoder()
    train(m, augmented, "actions25.pt")
    n = Controller()
    delta = n.load_state_dict(
        torch.load(C + "aligned.pt", weights_only=True), strict=False
    )
    assert not delta.unexpected_keys and all(
        k.startswith("act.strategy.") for k in delta.missing_keys
    )
    preference(n.act.strategy)
    n.act.decoder = m
    torch.save(n.state_dict(), C + "strategy.pt")


if __name__ == "__main__":
    run()
