"""Small curriculum of neighbor-aware drops. Fitted demonstrations only, never on a rollout."""

from pathlib import Path

import numpy as np

from floating_scene import remove_tape
from sim import Sim
from training.float_calibration import features
from training.float_dynamics import states, test
from training.float_teacher import BOUNDS, Demonstrations, demos, populate
from training.rollin import diagnostics

DATA = Path("data/float")


def run():
    rng = np.random.default_rng(349416)
    s = Sim(render=False, light_render=True)
    remove_tape(s)
    solver = Demonstrations()
    versions = demos()
    coef = np.load(DATA / "calibration.npy")
    variations = np.array([0, -0.45, -0.75, -1.0, -1.25, -1.5, -1.85])
    records = []
    for i in [20, 23, 26, 32]:
        cases = [state for c, last, state in states() if c * 9 + last * 3 == i // 3 * 3]
        c = i // 9
        version = versions[i]
        errors = []
        for k, state in enumerate(cases[:8]):
            site = rng.uniform(*BOUNDS)
            populate(s, state, c, site)
            d, _, _, held = diagnostics(s, c)
            assert held
            estimate = d[1] + rng.normal(0, 0.23)
            base = version[0] + estimate * version[1]
            shift = features(site[None], np.array([estimate])) @ coef[i]
            target = (
                site[None] + (shift + np.stack([variations * 0, variations], 1)) / 1000
            )
            moves = solver.targets(np.tile(base, (len(variations), 1, 1)), target)
            distances = []
            for j, move in enumerate(moves):
                z = test(s, state, site, c, move[:106], True)
                records.append(np.r_[i, k, variations[j], site, estimate, z[-1, :2]])
                distances.append(np.linalg.norm(z[-1, :2]))
            errors.append(distances)
        error = np.stack(errors)
        count = (error < 2).sum(0)
        best = (count - np.minimum(error, 5).mean(0) * 0.25).argmax()
        print(
            i,
            "count",
            count,
            "med",
            np.median(error, axis=0).round(2),
            "choice",
            variations[best],
            flush=True,
        )
        coef[i, 0, 1] += variations[best]
        np.save(DATA / "contact_labels.npy", np.stack(records))
    np.save(DATA / "revised.npy", coef)
    s.close()


if __name__ == "__main__":
    run()
