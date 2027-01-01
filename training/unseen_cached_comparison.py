"""Verify recorded aggregate wrist-selection results without rendering the scenes."""

from training.kit_data import prepare
from training.unseen_compare import load, score
from training.unseen_comparison_check import model


def run():
    prepare()
    net = model()
    for label, old, new in (
        ("u108", (20, 84), (14, 80)),
        ("u80", (9, 73), (6, 71)),
        ("u112", (25, 144), (20, 140)),
    ):
        data = load(label)
        a, b = score(None, data), score(net, data)
        assert a[:2] == old and b[:2] == new and b[2] == 0
        print(label, "before", a, "after", b, flush=True)


if __name__ == "__main__":
    run()
