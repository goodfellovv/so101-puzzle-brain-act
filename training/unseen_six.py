"""Install six visual kits in a single model and audit the text embeddings."""

import json
from pathlib import Path

import torch

from brain_act.corrective_policy import CorrectiveACT
from brain_act.phrase_policy import LocalPhrases
from evaluate import checksum
from library_scene import COMMANDS
from reference_policy import load
from training.kit_data import prepare
from training.unseen_byte_attention import predict
from training.unseen_grip_data import MODELS
from training.unseen_guard_package import same
from training.unseen_joint_package import OUT as BASE
from training.unseen_many import CARDS as EXTRA
from training.unseen_texture import read
from unseen_catalogue import compile_cards

WEIGHTS = MODELS / "u280.pt"
DIGEST = "0bbfdde95e4ce2ced966f3a8d387efb06b69c1a45eb9216817e7b34cf2438515"
MUSIC = Path("experiments/unseen/cards/music.json")
CARDS = [
    *EXTRA,
    (Path("data/unseen/toys.zip"), Path("experiments/unseen/cards/toys.json")),
    (Path("data/unseen/music.zip"), MUSIC),
]


def prompts():
    return COMMANDS + tuple(c for _, m in CARDS for _, c in json.loads(m.read_text()))


@torch.inference_mode()
def run():
    prepare()
    assert checksum(BASE) == DIGEST
    fresh = compile_cards(read(BASE), CARDS)
    if not WEIGHTS.exists():
        torch.save(fresh, WEIGHTS)
    del fresh
    second = compile_cards(read(BASE), CARDS)
    count = same(second, read(WEIGHTS))
    texts = second["names"]
    del second
    net = load(WEIGHTS)
    assert isinstance(net.act, CorrectiveACT)
    assert isinstance(net.brain.instruction, LocalPhrases)
    assert len(net.act.core.memory) == 6 and len(prompts()) == 36
    correct = predict(net.brain.instruction, texts) == torch.arange(
        36
    ).repeat_interleave(4)
    print(
        "model",
        checksum(WEIGHTS),
        "tensors",
        count,
        "correct",
        int(correct.sum()),
        "passed",
        bool(correct.all()),
        flush=True,
    )


if __name__ == "__main__":
    run()
