"""U226. Signed comparison and a hard-example curriculum in a compact CPU MLP."""

from pathlib import Path

import numpy as np

MODEL = Path("checkpoints/unseen/u226.npz")


def patches():
    old = np.load("data/closed/pairs.npy", mmap_mode="r")
    new = np.load("data/unseen/u218.npy", mmap_mode="r")

    def channels(reference, current):
        c = current.mean(axis=-1, dtype=np.float32) / 255
        delta = c - reference.mean(axis=-1, dtype=np.float32) / 255
        return np.stack([c - 0.5, delta, np.abs(delta)], 1).reshape(len(c), -1)

    def first(ids):
        x = old[ids]
        return channels(x[:, 0], x[:, 1])

    def second(ids):
        return channels(new[ids // 2, 0], new[ids // 2, 1 + ids % 2])

    return first, second


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -40, 40)))


def forward(weights, x):
    w, b, u, c = weights
    a = x @ w + b
    y = sigmoid(a)
    h = a * y
    return (h @ u + c).ravel(), (x, a, y, h)


def train_step(weights, opt, batch, step):
    x, truth = batch
    score, (_, a, y, h) = forward(weights, x)
    e = sigmoid(score) - truth
    loss = (e * (1 + np.abs(e)) / len(e))[:, None]
    grad = (loss @ weights[2].T) * (y + a * y * (1 - y))
    gradients = (x.T @ grad, grad.sum(0), h.T @ loss, loss.sum(0))
    rate = 0.0015 if step <= 320 else 0.00065
    for p, g, (m, v) in zip(weights, gradients, opt, strict=True):
        m *= 0.9
        m += 0.1 * g
        v *= 0.99
        v += 0.01 * g * g
        p -= rate * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.99**step)) + 1.0e-7)


def scores(model, fn, start, end):
    return np.concatenate(
        [
            forward(model, fn(ids))[0]
            for ids in np.array_split(np.arange(start, end), (end - start) // 64)
        ]
    )


def count(values):
    return int((values[::2] > 0).sum()), int((values[1::2] > 0).sum())


def report(net, one, two):
    return count(scores(net, one, 1536, 2048)), count(scores(net, two, 1536, 1920))


def difficult(model, fn):
    pred = scores(model, fn, 0, 1536)
    labels = np.where(np.arange(1536) % 2 == 0, 1, -1)
    weight = 1 + 3 * (labels * pred < 1.5)
    print("repeat", int((weight > 1).sum()), "training examples", flush=True)
    return weight / weight.sum()


def run():
    assert not MODEL.exists()
    rng = np.random.default_rng(586137)
    first, second = patches()
    net = [
        rng.normal(0, 0.018, (4320, 48)).astype("f"),
        np.zeros(48, "f"),
        rng.normal(0, 0.25, (48, 1)).astype("f"),
        np.zeros(1, "f"),
    ]
    opt = [(np.zeros_like(p), np.zeros_like(p)) for p in net]
    p = q = None
    for k in range(1, 641):
        if k == 321:
            p = difficult(net, first)
            q = difficult(net, second)
        a, b = rng.choice(1536, 24, p=p), rng.choice(1536, 40, p=q)
        labels = ((np.r_[a, b] % 2) == 0).astype("f")
        train_step(net, opt, (np.concatenate([first(a), second(b)]), labels), k)
        if k % 20 == 0:
            old, shifted = report(net, first, second)
            print(k, old, shifted, flush=True)
            if old[0] >= 253 and old[1] <= 2 and shifted[0] >= 190 and shifted[1] <= 2:
                np.savez(MODEL, w=net[0], b=net[1], u=net[2], c=net[3])
                print("selected", k, "passed True", flush=True)
                return
    print("passed False", flush=True)


if __name__ == "__main__":
    run()
