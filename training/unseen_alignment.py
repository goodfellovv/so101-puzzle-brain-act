"""U292. Train ordered text correspondence only on artificial registered words."""

import argparse
import random

import torch
from torch.nn import functional as F

from brain_act.phrase_policy import LocalPhrases
from brain_act.ranked_request import RankedRequest, RequestAlignment
from evaluate import checksum
from training.kit_data import prepare
from training.unseen_byte_attention import predict
from training.unseen_grip_data import MODELS
from training.unseen_phrases import DEV, TRAIN
from training.unseen_unknown import batch, encoder, evaluate

PATH = MODELS / "u292.pt"


@torch.no_grad()
def proposals(model, rng, forms, n):
    query, refs = batch(rng, forms, n)
    winner = predict(LocalPhrases(model, refs), query)
    return query, refs[::4][winner], winner


@torch.no_grad()
def accuracy(layer, samples):
    n = 0
    pos = neg = 0
    for query, examples, winner in samples:
        result = layer(query, examples).squeeze(1)
        pos += int(((result[:32] <= 0) & (winner[:32] == torch.arange(32))).sum())
        neg += int((result[32:] > 0).sum())
        n += 32
    assert n == 320
    return pos, neg


def training_labels(examples):
    # Labels for the auxiliary loss only. All synthetic references are created
    # by batch() from a fixed prefix, a random noun and a period.
    width = (examples != 0).sum(1, True)
    ids = torch.arange(examples.size(1))[None]
    return ((ids >= len("Собери ".encode())) & (ids < width - 1)).float()


def run():
    assert not PATH.exists()
    torch.manual_seed(468025)
    fit, dev = random.Random(468025), random.Random(624948)
    model = encoder()
    layer = RequestAlignment()
    tests = [proposals(model, dev, DEV, 32) for i in range(10)]
    opt = torch.optim.AdamW(
        [
            {"params": [layer.salience.weight, layer.position], "lr": 0.14},
            {"params": layer.byte.parameters(), "lr": 0.006},
            {"params": layer.recognize.parameters(), "lr": 0.01},
        ],
        weight_decay=0.001,
    )
    high = last = 0
    for step in range(1, 601):
        query, examples, winner = proposals(model, fit, TRAIN, 24)
        label = (winner != torch.arange(48)).float()
        logits = layer(query, examples).flatten()
        aux = F.binary_cross_entropy_with_logits(
            layer.importance(examples), training_labels(examples)
        )
        loss = F.binary_cross_entropy_with_logits(logits, label) + 6 * aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 2)
        opt.step()
        if step % 20:
            continue
        pos, neg = accuracy(layer, tests)
        print(step, "known", pos, "unknown", neg, flush=True)
        if pos >= 306 and neg >= 304:
            torch.save(layer.state_dict(), PATH)
            print("model", checksum(PATH), "passed True", flush=True)
            return
        if pos + neg > high:
            high, last = pos + neg, step
        if step - last >= 140:
            break
    print("passed False", flush=True)


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["train", "evaluate"])
    if p.parse_args().task == "train":
        run()
    else:
        evaluate(PATH, RequestAlignment, RankedRequest)
