"""Generate Russian supervision only on the training side. Test phrases are disjoint."""

import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import BertModel

from brain_act.language import Language
from task import COMMANDS

NAMES = [
    "клубника клубнику клубники клубникой клубничку клубнички",
    "яблоко яблока яблоком яблочко яблочка",
    "вишня вишню вишни вишней вишенку вишенки",
    "банан банана бананом бананчик бананчика",
    "груша грушу груши грушей грушку грушки",
    "виноград винограда виноградом виноградинки виноградную",
]
AREAS = [
    "верхний ряд|сверху|верхнюю половину|два верхних кубика|верх|верхнюю часть",
    "нижний ряд|снизу|нижнюю половину|два нижних кубика|низ|нижнюю часть",
    "левый столбец|слева|левую половину|два левых кубика|левую часть|левый край",
    "правый столбец|справа|правую половину|два правых кубика|правую часть|правый край",
    "верхний левый угол|слева вверху|левый верхний|сверху слева|левый верхний угол|слева сверху|верхний левый",
    "верхний правый угол|справа вверху|правый верхний|сверху справа|правый верхний угол|справа сверху|верхний правый",
    "нижний левый угол|слева внизу|левый нижний|снизу слева|левый нижний угол|слева снизу|нижний левый",
    "нижний правый угол|справа внизу|правый нижний|снизу справа|правый нижний угол|справа снизу|нижний правый",
]
BEGIN = [
    "верхнего левого|левого верхнего угла|верхнего левого кубика",
    "правого верхнего|верхнего правого угла|верхнего правого кубика",
    "нижнего левого|левого нижнего угла|нижнего левого кубика",
    "правого нижнего|нижнего правого угла|нижнего правого кубика",
]
VERBS = [
    "сложи",
    "сделай",
    "составь",
    "пожалуйста собери",
    "выложи",
    "собери",
    "хочу",
    "можешь собрать",
    "покажи",
    "получится собрать",
    "нужна картинка",
    "поставь",
    "закончи",
    "дособери",
    "мне нужен пазл",
    "",
]


def examples():
    r = random.Random(30152)
    choose = r.choice
    train = {}
    checks = {}

    def add(text, f, a=0, p=0):
        train[" ".join(text.split())] = (f, a, p)

    for f, group in enumerate(NAMES):
        for j in range(650):
            name = choose(group.split())
            fruit = (
                choose(
                    [
                        "пазл",
                        "мозаику",
                        "картинку из кубиков",
                        "из четырёх кубиков",
                        "",
                        "",
                        "изображение",
                    ]
                )
                + " "
                + name
            )
            cmd = choose(VERBS) + " " + fruit
            if j < 130:
                add(
                    cmd
                    + choose(
                        [
                            " целиком",
                            " полностью",
                            "",
                            " из кубиков",
                            "!",
                            " для меня",
                            " до конца",
                            " из всех деталей",
                        ]
                    ),
                    f,
                )
            elif j < 450:
                a = j % 8
                area = choose(["только ", "лишь ", "один ", "", ""]) + choose(
                    AREAS[a].split("|")
                )
                add(
                    choose(
                        [
                            cmd + ", " + area,
                            choose(VERBS) + " " + area + " " + fruit,
                            fruit + " " + choose(VERBS) + " " + area,
                        ]
                    ),
                    f,
                    a + 1,
                )
            else:
                p = j % 4
                start = choose(
                    ["начни с ", "начиная с ", "сперва с ", "сначала с "]
                ) + choose(BEGIN[p].split("|"))
                first = choose(["первым ", "сначала ", "сперва "]) + choose(
                    AREAS[p + 4].split("|")
                )
                order = choose([start, first])
                add(
                    choose(
                        [
                            cmd + ", " + order,
                            order + ", " + cmd,
                            cmd + " " + order + ", потом остальные",
                        ]
                    ),
                    f,
                    0,
                    p + 1,
                )
            if j < 80:
                add(
                    choose(
                        [
                            "не собирай ",
                            "не надо собирать ",
                            "не трогай ",
                            "отмени ",
                            "отмена ",
                            "оставь в покое ",
                        ]
                    )
                    + fruit,
                    6,
                )
        name = group.split()[1] if f in (0, 2, 4) else group.split()[0]
        gen = group.split()[2 if f in (0, 2, 4) else 1]
        cases = [
            (f"Разложи детали так, чтобы получилась картинка — {name}.", 0, 0),
            (f"Сможешь закончить изображение {gen}?", 0, 0),
            (f"Хочется увидеть {name} из всех четырёх частей", 0, 0),
            (f"Давай пока только верхний ряд для {gen}", 1, 0),
            (f"У {gen} мне нужна лишь нижняя половина", 2, 0),
            (f"Заполни слева два места для {gen}", 3, 0),
            (f"Робот, правый столбец для {gen}, пожалуйста", 4, 0),
            (f"Хочу единственный фрагмент {gen} сверху слева", 5, 0),
            (f"Фрагмент {gen} вверху справа", 6, 0),
            (f"Положи кусочек {gen} внизу слева", 7, 0),
            (f"Установи только правый нижний кубик {gen}", 8, 0),
            (f"Весь рисунок {gen}, начни с левого верхнего", 0, 1),
            (f"Пусть первым будет верхний правый, соберём {name}", 0, 2),
            (f"Для {gen} начни с нижнего левого угла", 0, 3),
            (f"Выложи мне {name} целиком, сначала снизу справа", 0, 4),
        ]
        for t, a, p in cases:
            checks[t] = (f, a, p)
    for n in [
        "апельсин",
        "мячик",
        "сливу",
        "персик",
        "дом",
        "цветок",
        "ананас",
        "лимон",
        "пазл",
        "арбуз",
        "черешню",
        "машину",
        "киви",
        "ягоду",
        "фрукты",
        "робот",
    ]:
        for v in VERBS:
            add(v + " " + n, 6)
    for t in [
        "стоп",
        "ничего не делай",
        "остановись",
        "пауза",
        "отмена",
        "",
        "собери",
        "не надо",
        "хватит",
        "не двигайся",
    ]:
        add(t, 6)
    for t in [
        "Пожалуйста, не собирай банан",
        "Сложи мандарин",
        "Хочу дыню",
        "Остановись сейчас",
        "Убери пирамидку",
        "Не надо собирать яблоко",
    ]:
        checks[t] = (6, 0, 0)
    standard = {s: (f, 0, 0) for f, s in enumerate(COMMANDS.values())}
    test = {**standard, **checks}
    held = {s.strip().lower().strip(".!?") for s in test}
    return {s: t for s, t in train.items() if s.lower().strip(".!?") not in held}, test


def main():
    torch.manual_seed(30152)
    root = Path("downloads/rubert")
    config = json.loads((root / "config.json").read_text())
    tok = (root / "tokenizer.json").read_text()
    model = Language(config, tok).eval()
    model.bert.load_state_dict(
        BertModel.from_pretrained(root, add_pooling_layer=False).state_dict()
    )
    train, test = examples()
    print("train", len(train), "check", len(test))
    Path("data/vla/commands.json").write_text(
        json.dumps(
            {"training": train, "validation": test}, ensure_ascii=False, indent=2
        )
    )
    seq = list(train) + list(test)
    x = torch.cat([model.features(seq[i : i + 48]) for i in range(0, len(seq), 48)])
    y = torch.tensor(list(train.values()) + list(test.values()))
    opt = torch.optim.AdamW(model.read.parameters(), lr=0.006)
    for i in range(600):
        ids = torch.randint(len(train), (96,))
        loss = sum(
            F.cross_entropy(l, t)
            for l, t in zip(
                model.read(x[ids]).split([7, 9, 5], 1), y[ids].T, strict=True
            )
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 49:
            q = model.decode(x[len(train) :])
            hits = q == y[len(train) :]
            print(
                i + 1,
                "standard",
                int(hits[:6].all(1).sum()),
                "columns",
                hits.sum(0).tolist(),
                "exact",
                int(hits.all(1).sum()),
                "/",
                len(test),
            )
            if hits.all():
                break
    for s, pred, ok in zip(test, q, hits.all(1), strict=True):
        if not ok:
            print(s, "target", test[s], "got", pred.tolist())
    torch.save(
        {"config": config, "tokenizer": tok, "language": model.state_dict()},
        "checkpoints/L01.pt",
    )


if __name__ == "__main__":
    main()
