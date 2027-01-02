"""U274-U276. Retrieval under previously unseen positive instructions."""

import argparse
import random

import torch
from torch.nn import functional as F

from brain_act.phrase_policy import ByteAttention, LocalPhrases
from evaluate import checksum
from reference_setup import names
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_phrases import AUDIT, DEV, TRAIN, batch, input_batch
from training.unseen_texture import read

PATH = MODELS / "u274.pt"
FRESH = (
    "Собери из этих кубиков {}.",
    "Пора собрать {}",
    "Сможешь сделать {} из четырёх кубиков?",
    "Хочу, чтобы ты собрал {}.",
    "Давай теперь {}!",
    "Сложи на столе {}.",
    "Помоги мне собрать {}",
    "Составь из них {}",
    "Собери-ка {} из деталей.",
    "Из этих четырёх частей собери {}",
    "Теперь очередь собрать {}.",
    "Собери {} из моих кубиков.",
)


def predict(head, q):
    return torch.cat([head(z).argmax(1) for z in q.split(8)])


@torch.no_grad()
def accuracy(model, tests):
    correct = 0
    for q, r in tests:
        pred = predict(LocalPhrases(model, r), q)
        correct += int((pred == torch.arange(len(q))).sum())
    return correct


def train():
    assert not PATH.exists()
    torch.manual_seed(1394876)
    fit = random.Random(1394876)
    val = random.Random(6147859)
    tests = [batch(val, DEV, 32) for i in range(8)]
    model = ByteAttention()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    best, last = 0, 0
    for step in range(1, 601):
        model.train()
        q, r = batch(fit, TRAIN, 24)
        idx = torch.arange(len(q)) * 4 + torch.randint(4, (len(q),))
        keys, attention = model.catalogue(r[idx])
        logits = model(q, keys, attention)
        loss = F.cross_entropy(40 * logits, torch.arange(len(q)))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
        if step % 20:
            continue
        model.eval()
        score = accuracy(model, tests)
        print(step, score, flush=True)
        if score >= 250:
            torch.save(model.state_dict(), PATH)
            print("model", checksum(PATH), "passed True", flush=True)
            return
        if score > best:
            best, last = score, step
        if step - last >= 160:
            break
    print("passed False", flush=True)


@torch.inference_mode()
def validate(fresh):
    from training.unseen_five import names as registered

    labels = registered()
    refs = names(labels)
    assert len(labels) == 30
    model = ByteAttention().eval()
    model.load_state_dict(read(PATH))
    net = LocalPhrases(model, refs)

    def count(query, n):
        return (
            (predict(net, query) == torch.arange(30).repeat_interleave(n))
            .view(5, -1)
            .sum(1)
        )

    original = count(refs, 4)
    words = [s.removeprefix("Собери ").removesuffix(".") for s in labels]
    forms = FRESH if fresh else AUDIT
    queries = input_batch([pattern.format(word) for word in words for pattern in forms])
    scores = count(queries, len(forms))
    total, per = (335, 62) if fresh else (216, 38)
    print(
        "model",
        checksum(PATH),
        "original",
        original.tolist(),
        "new",
        scores.tolist(),
        "total",
        int(scores.sum()),
        "passed",
        bool(original.sum() == 120 and scores.sum() >= total and scores.min() >= per),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["train", "repeat", "fresh"])
    t = p.parse_args().task
    if t == "train":
        train()
    else:
        validate(t == "fresh")
