"""Reproduce the alternate distribution and test a frozen candidate comparison."""


from brain_act.comparison import Comparison
from evaluate import checksum
from training.unseen_coherence import DEV, cloth
from training.unseen_compare import load, score
from training.unseen_grip_data import MODELS
from training.unseen_rivals import collect
from training.unseen_texture import read

FROZEN = "8ecc00b534e9cb662e0b8f06bc5f907ac04d6b91acfffed7faa1c450c2bc095e"


def model():
    path = MODELS / "u109.pt"
    assert checksum(path) == FROZEN
    head = Comparison()
    head.load_state_dict(read(path))
    return head.eval()


if __name__ == "__main__":
    collect(DEV, cloth)
    dev = load(DEV[-1])
    before = score(None, dev)
    assert before[:2] == (9, 73), before
    after = score(model(), dev)
    ok = after[0] <= 9 and after[1] <= 74 and after[2] <= 1
    print("original", before, "comparison", after, "passed", ok, flush=True)
