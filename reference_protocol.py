"""Fixed plans for short reference-conditioned diagnostics. Never loaded by the policy."""

import json
from dataclasses import dataclass
from pathlib import Path

from evaluate import checksum
from library_trial import DOG_PILOTS
from reference_scene import ReferenceSim, commands, sources
from training.kit_data import OUT
from trio_scene import ALL, TrioSim

SEED = 841610
WEIGHTS = "b76b426caeb29b255c016fdd78d742bd75bc796416827ae2d0ece1135c00c9f3"


def catalogue_index(state, artwork, commands):
    """Match the third simulator texture bank to a unique model entry, off-policy."""
    import torch

    from reference_setup import names

    refs = state.get("sources")
    items = refs if isinstance(refs, list) else [refs]
    if items.count(artwork) != 1:
        raise ValueError("This checkpoint is enrolled for different pictures")
    index = items.index(artwork) + 2
    table = state["names"]
    if (
        table.shape != (24 * (len(items) + 2), 96)
        or not torch.equal(table[:48], names(commands[:12]))
        or not torch.equal(table[24 * index : 24 * (index + 1)], names(commands[12:]))
    ):
        raise ValueError("Command memory does not match the registered artwork")
    return index


def bind_catalogue(task, state, artwork, commands):
    """Set the expected answer in the evaluator. Scene IDs never enter the policy."""
    index = catalogue_index(state, artwork, commands)
    if task.kit not in (0, 2):
        raise ValueError("The procedural distractor bank is not a request")
    task.expected_collection = index if task.kit == 2 else 0
    if isinstance(state["sources"], list):
        return {"catalogue_index": index, "catalogue_size": len(state["sources"]) + 2}
    return {}


@dataclass(frozen=True)
class Protocol:
    seed: int
    weights: Path
    digest: str
    labels: tuple
    trials: tuple
    kit: tuple = ()
    public: bool = False

    def environment(self):
        return ReferenceSim(*self.kit, public=self.public) if self.kit else TrioSim()

    @property
    def metadata(self):
        result = {"sources": sources(*self.kit)} if self.kit else {}
        if self.public:
            result["public_scene"] = True
        return result


def schedule(kit=None, benchmark=None):
    if not kit and benchmark is None:
        return Protocol(SEED, OUT / "k56.pt", WEIGHTS, ALL, tuple(DOG_PILOTS))
    if not kit or benchmark is None:
        raise ValueError("Provide both --kit and --benchmark")
    first = json.loads((benchmark / "first.json").read_text())
    plan = json.loads((benchmark / "inputs.json").read_text())
    labels = commands(*kit)
    weights = benchmark / "model.pt"
    if (
        first["seed"] != plan["seed"]
        or plan["weights"] != first["weights"]
        or checksum(weights) != first["weights"]
        or list(labels[12:]) != plan["commands"]
        or first["reference"] != plan["images"]
        or any(plan["images"][k] != v for k, v in sources(*kit).items())
        or len(first["trials"]) != 200
        or sum(r["correct"] for r in first["trials"]) != first["correct"]
        or first["correct"] < 180
    ):
        raise ValueError("Unverified inputs or first-tick threshold missed")
    return Protocol(
        83540561,
        weights,
        plan["weights"],
        labels,
        ((12, 4), (13, 2), (14, 3), (15, 0)),
        tuple(kit),
    )


def options(parser):
    parser.add_argument("--kit", type=Path, nargs=2, metavar=("ZIP", "JSON"))
    parser.add_argument(
        "--benchmark", type=Path, help="directory with first.json and model.pt"
    )
