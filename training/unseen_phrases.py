"""U270-U271. Learn retrieval on synthetic nouns. Real command words are held out."""

import argparse
import random

import torch
from torch.nn import functional as F

from brain_act.neural import text_input
from brain_act.phrase_policy import PhraseEncoder, RegisteredPhrases
from evaluate import checksum
from reference_policy import CommandMemory
from reference_setup import names
from training.kit_data import prepare
from training.unseen_grip_data import MODELS
from training.unseen_texture import read

PATH = MODELS / "u270.pt"
TRAIN = (
    "Собери {}.",
    "собери {}!",
    "Сделай {}",
    "Давай соберём {}.",
    "Пожалуйста, собери {}",
    "{}",
    "Картинка с кубиков — {}",
    "Можно {}?",
    "{} из этих кубиков",
    "Хочу {}",
    "Сложи мне {}.",
    "Собери {} пожалуйста",
    "Нужно сделать {}",
    "Твоя цель {}",
    "Выбери {} и собери",
    "Мне нужна картинка {}",
    "{} на столе",
    "Соберите {}.",
)
DEV = (
    "Сложи {}!",
    "Можно собрать {}?",
    "Из кубиков сделай {}",
    "Дай мне {}.",
    "Сможешь собрать {}?",
    "Теперь сделай {}",
    "Начни собирать {}",
    "{} собери, пожалуйста.",
)
AUDIT = (
    "Собери, пожалуйста, {}.",
    "Давай сложим {}!",
    "Я хочу увидеть {}",
    "Робот, собери {} из кубиков",
    "Попробуй собрать {}",
    "Мне бы {}",
    "СОБЕРИ {}",
    "{} — моя цель",
)
LETTERS = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"


def input_batch(prompts):
    assert all(len(s.encode("utf8")) <= 96 for s in prompts)
    return torch.cat([text_input(s) for s in prompts]) / 128


def draw(rng):
    word = "".join(rng.choices(LETTERS, k=rng.randint(3, 10)))
    if rng.random() < 0.12:
        word = "".join(rng.choices(LETTERS, k=4)) + " " + word[:6]
    return word


def batch(rng, forms, n):
    words = []
    while len(words) < n:
        word = draw(rng)
        if word not in words:
            words.append(word)
    registered = tuple("Собери " + w + "." for w in words)
    queries = []
    for word in words:
        phrase = rng.choice(forms).format(word)
        if rng.random() < 0.12:
            phrase = phrase.lower()
        queries.append(phrase)
    keys = names(registered)
    return input_batch(queries), keys


@torch.no_grad()
def accuracy(model, tests):
    total = 0
    for q, r in tests:
        head = CommandMemory(r) if model is None else RegisteredPhrases(model, r)
        total += int((head(q).argmax(-1) == torch.arange(len(q))).sum())
    return total


def train():
    assert not PATH.exists()
    torch.manual_seed(48274915)
    fit = random.Random(48274915)
    val = random.Random(6147859)
    tests = [batch(val, DEV, 32) for _ in range(8)]
    baseline = accuracy(None, tests)
    net = PhraseEncoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    print("full-prompt baseline", baseline, "of 256", flush=True)
    best, last = 0, 0
    for step in range(1, 801):
        net.train()
        q, r = batch(fit, TRAIN, 24)
        idx = torch.arange(len(q)) * 4 + torch.randint(4, (len(q),))
        a, b = net(torch.cat([q, r[idx]])).chunk(2)
        logits = 18 * a @ b.T
        y = torch.arange(len(a))
        loss = F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        opt.step()
        if step % 20:
            continue
        net.eval()
        score = accuracy(net, tests)
        print(step, score, flush=True)
        if score >= 235 and score >= baseline + 50:
            torch.save(net.state_dict(), PATH)
            print("model", checksum(PATH), "passed True", flush=True)
            return
        if score > best:
            best, last = score, step
        if step - last >= 180:
            break
    print("passed False", flush=True)


@torch.inference_mode()
def validate():
    from training.unseen_five import names as registered

    labels = registered()
    assert len(labels) == 30
    refs = names(labels)
    templates = CommandMemory(refs)
    encoder = PhraseEncoder().eval()
    encoder.load_state_dict(read(PATH))
    net = RegisteredPhrases(encoder, refs)

    def matches(head, query, n):
        return (
            (head(query).argmax(1) == torch.arange(30).repeat_interleave(n))
            .view(5, -1)
            .sum(1)
        )

    original = matches(net, refs, 4)
    words = [s.removeprefix("Собери ").removesuffix(".") for s in labels]
    phrases = [pattern.format(word) for word in words for pattern in AUDIT]
    queries = input_batch(phrases)
    new, base = matches(net, queries, 8), matches(templates, queries, 8)
    print(
        "frozen",
        checksum(PATH),
        "original",
        original.tolist(),
        "paraphrases",
        new.tolist(),
        "baseline",
        base.tolist(),
    )
    print(
        "passed",
        bool(original.sum() == 120 and new.sum() >= 216 and new.min() >= 38),
        flush=True,
    )


if __name__ == "__main__":
    prepare()
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    (validate if p.parse_args().test else train)()
