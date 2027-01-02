"""U289/290. Learn a missing-name category without examples from actual kits."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from brain_act.phrase_policy import ByteAttention
from brain_act.unknown import OptionalRequest, RequestEvidence
from evaluate import checksum
from reference_setup import names
from training.kit_data import prepare
from training.unseen_byte_attention import FRESH, PATH, predict
from training.unseen_grip_data import MODELS
from training.unseen_joint_package import DIGESTS
from training.unseen_phrases import DEV, LETTERS, TRAIN, draw, input_batch
from training.unseen_texture import read

PATH289 = MODELS / "u289.pt"
MISSING = ("forest", "ocean", "birds", "garden", "transport", "zoo")


def encoder():
    assert checksum(PATH) == DIGESTS[PATH]
    net = ByteAttention()
    net.load_state_dict(read(PATH))
    return net.requires_grad_(False).eval()


def batch(rng, forms, n):
    found, missing = [], []
    while len(found) < n:
        word = draw(rng)
        if word not in found:
            found.append(word)
    for word in found:
        other = word
        while other in found or other in missing:
            if rng.random() < 0.25:
                i = rng.choice([j for j, c in enumerate(word) if c != " "])
                other = word[:i] + rng.choice(LETTERS) + word[i + 1 :]
            else:
                other = draw(rng)
        missing.append(other)
    commands = []
    for word in found + missing:
        s = rng.choice(forms).format(word)
        commands.append(s.lower() if rng.random() < 0.12 else s)
    return input_batch(commands), names(["Собери " + w + "." for w in found])


@torch.no_grad()
def features(model, classifier, rng, forms, n):
    q, refs = batch(rng, forms, n)
    net = OptionalRequest(model, refs, classifier)
    scores, evidence = zip(*(net.features(x) for x in q.split(8)), strict=True)
    return torch.cat(scores), torch.cat(evidence)


@torch.no_grad()
def accuracy(head, logits, evidence):
    out = head(logits, evidence).argmax(1).reshape(-1, 2, 32)
    return int((out[:, 0] == torch.arange(32)).sum()), int((out[:, 1] == 32).sum())


def train():
    assert not PATH289.exists()
    torch.manual_seed(285561)
    fit = random.Random(285561)
    dev = random.Random(624948)
    model = encoder()
    layer = RequestEvidence()
    samples = [features(model, layer, dev, DEV, 32) for i in range(10)]
    valid = [torch.cat(a) for a in zip(*samples, strict=True)]
    print(
        "known ceiling",
        int((valid[0].argmax(1).reshape(-1, 2, 32)[:, 0] == torch.arange(32)).sum()),
        flush=True,
    )
    opt = torch.optim.AdamW(layer.parameters(), lr=0.005)
    label = torch.arange(48).ge(24).float()
    high = last = 0
    for step in range(1, 501):
        scores, evidence = features(model, layer, fit, TRAIN, 24)
        logit = layer(scores, evidence)[:, -1]
        loss = F.binary_cross_entropy_with_logits(logit, label)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 2)
        opt.step()
        if step % 20:
            continue
        known, unknown = accuracy(layer, *valid)
        print(step, "known", known, "unknown", unknown, flush=True)
        if known >= 306 and unknown >= 304:
            torch.save(layer.state_dict(), PATH289)
            print("model", checksum(PATH289), "passed True", flush=True)
            return
        if known + unknown > high:
            high, last = known + unknown, step
        if step - last >= 140:
            break
    print("passed False", flush=True)


def missing():
    return tuple(
        c
        for k in MISSING
        for _, c in json.loads(Path(f"experiments/unseen/cards/{k}.json").read_text())
    )


def expanded(words, forms=FRESH):
    nouns = [s.removeprefix("Собери ").removesuffix(".") for s in words]
    return [t.format(w) for w in nouns for t in forms]


@torch.inference_mode()
def evaluate(path=PATH289, head=RequestEvidence, memory=OptionalRequest):
    from training.unseen_six import prompts

    known, unknown = prompts(), missing()
    assert len(set(known + unknown)) == 72
    registered = names(known)
    gate = head()
    gate.load_state_dict(read(path))
    net = memory(encoder(), registered, gate).eval()
    original = predict(net, registered)
    correct = int((original == torch.arange(36).repeat_interleave(4)).sum())
    scores = []
    for i, labels in enumerate((known, unknown)):
        queries = expanded(labels)
        pred = predict(net, input_batch(queries))
        idx = torch.arange(36).repeat_interleave(len(FRESH))
        valid = pred == (36 if i else idx)
        scores.append(int(valid.sum()))
        for j in torch.where(~valid)[0].tolist():
            k = int(pred[j])
            print("error", queries[j], "=>", known[k] if k < 36 else None, flush=True)
    print(
        "original",
        correct,
        "positive",
        scores[0],
        "unknown",
        scores[1],
        "passed",
        correct == 144 and scores[0] >= 420 and scores[1] >= 428,
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["train", "evaluate"])
    (train if p.parse_args().task == "train" else evaluate)()
