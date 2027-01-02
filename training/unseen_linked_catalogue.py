"""U318. Register every available artwork, including overlapping names."""

from collections import Counter
from pathlib import Path

import torch

from brain_act.neural import hard
from evaluate import checksum
from reference_policy import build
from training.kit_data import prepare
from training.unseen_guard_package import same
from training.unseen_name_evidence import WEIGHTS as BINDING
from training.unseen_widen import ENLARGED, PACKAGE, ROOT, read
from unseen_catalogue import _fixed, compile_cards, extend

OUT = ROOT / "u318.pt"
SOURCE = "80857236d24193aed96929c1e6221297ebb0b4599950244d71ba56a988a5b080"
BASE = "197524f1470eca1ccdb793662d7f9837fa94cf8f616bdf29b4d6f94180fa68e3"
EXTRA = ("kitchen", "birds", "forest", "garden", "zoo", "transport", "islands")


def kit(slug):
    return Path(f"data/unseen/{slug}.zip"), Path(
        f"experiments/unseen/cards/{slug}.json"
    )


def assemble():
    assert checksum(ENLARGED) == SOURCE and checksum(PACKAGE) == BASE
    original = state = read(ENLARGED)
    for i, slug in enumerate(EXTRA):
        addition = compile_cards(read(PACKAGE), [kit(slug)])
        state = extend(state, addition, binding=read(BINDING) if i == 0 else None)
        print(slug, "pictures", len(state["names"]) // 4, flush=True)
    for k in ("top", "hand", "names", "grip"):
        assert torch.equal(original[k], state[k][: len(original[k])])
    assert torch.equal(original["prototypes"], state["prototypes"][:, :42])
    stable = same(_fixed(original), _fixed(state))
    assert same(state["binding"], read(BINDING))
    print("unchanged", stable, flush=True)
    return state


@torch.inference_mode()
def check(state):
    net = build(state)
    assert net.act.core.memory.size(0) == 14
    text = state["names"]
    assert text.shape == (336, 96)
    count = Counter(t.numpy().tobytes() for t in text[::4])
    assert sorted(count.values()) == [1] * 80 + [2] * 2
    labels = torch.arange(84).repeat_interleave(4)
    request = hard(torch.cat([net.brain.instruction(q) for q in text.split(4)]))[:, :84]
    assert request.shape == (336, 84)
    support = torch.full((336, 14, 4), 0.001)
    support[torch.arange(336), labels // 6, 0] = 0.999
    binding = net.brain.binding
    observed = binding(request, support).argmax(1)
    similar = (request @ binding.aliases).sum(1) > 1
    assert int(similar.sum()) == 16
    conflict = torch.full_like(support[similar], 0.001)
    conflict[:, :, 0] = (request[similar] @ binding.aliases).unflatten(1, (14, 6)).sum(
        -1
    ) * 0.998 + 0.001
    ambiguous = binding(request[similar], conflict).argmax(1)
    print(
        "grounded",
        int((labels == observed).sum()),
        "of",
        len(labels),
        "abstain",
        int((ambiguous == 84).sum()),
        "of",
        len(ambiguous),
        flush=True,
    )
    assert torch.equal(observed, labels) and (ambiguous == 84).all()


if __name__ == "__main__":
    prepare()
    state = assemble()
    check(state)
    if not OUT.exists():
        torch.save(state, OUT)
    print("verified", same(state, read(OUT)), checksum(OUT), "passed True", flush=True)
