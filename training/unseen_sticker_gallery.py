"""Portable review of paired first decisions on the 20 U335 tables. No model or JS."""

import argparse
import base64
import hashlib
import io
import json
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("experiments/unseen")
INPUT = Path("outputs/unseen/u334")
NAMES = ("Верхняя левая", "Верхняя правая", "Нижняя левая", "Нижняя правая")
CSS = """
*{box-sizing:border-box}body{margin:0;background:#f4f3ef;color:#162c37;font:16px/1.5 system-ui,sans-serif}
main{width:min(1020px,96%);margin:0 auto;padding:32px 10px 60px}h1{font-size:clamp(26px,4vw,40px);line-height:1.13;margin:12px 0}
p{margin:10px 0 15px;max-width:85ch}.tag,.stat{font-weight:750;color:#116452}nav{display:grid;grid-template-columns:repeat(10,1fr);gap:5px;margin:12px 0 18px}
label{text-align:center;background:white;border-radius:4px;padding:8px 0;font-weight:650;cursor:pointer}label:hover{background:#d9ebe7}
input{position:absolute;opacity:0;width:1px;height:1px}article{display:none;margin:0 0 16px}
h2{font-size:21px;margin:0 0 10px}.views{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:0 0 14px}
figure{margin:0;background:#162c37;color:white;border-radius:7px;overflow:hidden}img{width:100%;height:auto;display:block}figcaption{padding:7px 14px}
.row{display:grid;grid-template-columns:1.4fr 1fr 1fr 1.15fr .8fr;gap:7px;align-items:center}
.head{font-weight:600;color:#40575e;margin:16px 14px 5px;font-size:14px}
details{border-radius:5px;margin-bottom:4px;background:white}summary{cursor:pointer;list-style:none;padding:10px 14px}summary::-webkit-details-marker{display:none}
summary:hover{background:#edf5f2}summary b:before{content:"+ ";color:#437e73}details[open] summary b:before{content:"− "}
.ok{color:#116452}.bad{background:#ffe5d4;color:#882b0d}.bad,.ok{font-weight:680;display:inline-block;padding:3px 6px;border-radius:5px}
.grid{display:inline-grid;grid-template-columns:repeat(2,17px);grid-template-rows:repeat(2,17px);gap:2px;vertical-align:middle;margin-left:10px}
i{border-radius:2px;background:#dfe4e5}i.y{background:#147260}i.z{background:#e8a325;outline:1px solid #86551f}
.info{padding:8px 16px 14px;background:#eaf1f2;overflow-wrap:anywhere}code{font:14px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}
small{display:block;color:#465b63}footer{margin-top:24px;padding-top:12px;border-top:1px solid #b1c2c5;overflow-wrap:anywhere}
@media(max-width:700px){main{padding:12px 3px}nav{grid-template-columns:repeat(5,1fr)}.head{display:none}.row{grid-template-columns:1fr 1fr 1fr;gap:7px;font-size:14px}
.row b{grid-column:span 2}.info{font-size:14px}.row span[data-k]:before{display:block;content:attr(data-k);font-size:12px;color:#425962}
figcaption{font-size:13px;padding:5px}.grid{margin-left:4px}.views{gap:4px}}
"""


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def photo(x, digest, title):
    assert x.shape == (240, 320, 3) and sha(x.tobytes()) == digest
    f = io.BytesIO()
    Image.fromarray(x).save(f, "PNG")
    encoded = base64.b64encode(f.getvalue()).decode()
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as check:
        assert sha(check.tobytes()) == digest
    return f'<figure><img alt="{title}" width="320" height="240" src="data:image/png;base64,{encoded}"><figcaption>{title}</figcaption></figure>'


def goal(x):
    return NAMES[x["goal"][3]] if x["goal"] else "STOP"


def grid(parts, choice=None):
    squares = "".join(
        '<i class="' + ("z" if i == choice else "y" if i in parts else "") + '"></i>'
        for i in range(4)
    )
    return f'<span class="grid" aria-label="Части {parts}">{squares}</span>'


def mark(v):
    return (
        '<span class="ok">Верно</span>'
        if v["correct"]
        else '<span class="bad">Ошибка</span>'
    )


def item(name, r):
    new = r["registered"]
    old = r["control"]
    expected = r["expected"]
    fields = new["goal"]
    u = ", ".join(f"{n:+.7f}" for n in new["raw"])
    prefix = (
        "Выход ACT в радианах" if fields else "При STOP выход ACT не передаётся в руку"
    )
    return f"""<details><summary class="row"><b>{escape(name)}</b>
    <span data-k="Есть">{len(expected)} {grid(expected)}</span>
    <span data-k="Ответ сети">{new["count"]} {grid(new["parts"], fields[3] if fields else None)}</span>
    <span data-k="Первая цель">{goal(new)}</span>
    <span data-k="Проверка">{mark(new)}</span></summary>
    <div class="info">Цель новой сети <code>{fields if fields else "STOP"}</code>. {prefix} <code>[{u}]</code>
    <br>При стандартной схеме модель указала {old["count"]} из 4 {grid(old["parts"])} и выбрала «{goal(old)}». {mark(old)}</div></details>"""


def render(dest):
    d = ROOT / "u334"
    hashes = read(d / "hashes.json")
    commands = read(ROOT / "cards/kitchen.json")
    result = read(ROOT / "u335/results.json")
    assert result["plan"] == sha((d / "plan.json").read_bytes())
    rows = result["trials"]
    totals = result["summary"]
    assert len(rows) == 120
    for key in ["control", "registered"]:
        assert sum(r[key]["correct"] for r in rows) == totals[key]
    rules, radio, tabs, slides = [], [], [], []
    for i in range(20):
        cases = rows[6 * i : 6 * i + 6]
        assert [(x["scene"], x["picture"]) for x in cases] == [(i, j) for j in range(6)]
        n = len(cases[0]["expected"])
        hits = sum(r["registered"]["correct"] for r in cases)
        with np.load(INPUT / f"{i + 6:02}.npz") as z:
            views = photo(z["top"], hashes[i + 6][0], "Сверху · мозг") + photo(
                z["wrist"], hashes[i + 6][1], "С кисти · ACT"
            )
        panels = "".join(
            item(name, r) for (_, name), r in zip(commands, cases, strict=True)
        )
        rules.append(
            f"#s{i}:checked~#p{i}{{display:block}}#s{i}:checked~nav [for=s{i}]{{color:white;background:#162c37}}#s{i}:focus-visible~nav [for=s{i}]{{outline:3px solid #c47800}}"
        )
        radio.append(
            f'<input type="radio" name="scene" id="s{i}" aria-label="Стол {i:02}"'
            + (" checked" if i == 1 else "")
            + ">"
        )
        tabs.append(f'<label for="s{i}">{i:02}{" •" if hits < 6 else ""}</label>')
        slides.append(f"""<article id="p{i}"><h2>Стол {i:02} &nbsp;·&nbsp; Подходит {n} из 4 &nbsp;·&nbsp; Верных решений {hits} из 6</h2>
        <div class="views">{views}</div>
        <div class="row head"><span>Команда</span><span>Есть на столе</span><span>Ответ сети</span><span>Первая цель</span><span>Проверка</span></div>
        {panels}</article>""")
    text = f"""<!doctype html><html lang="ru"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SO-101 · Шесть команд на одном снимке</title><style>{CSS}{"".join(rules)}</style>
    <main><div class="tag">SO-101 &nbsp; / &nbsp; MUJOCO &nbsp; / &nbsp; U335</div>
    <h1>Шесть команд на одном снимке</h1>
    <p>Порядок сторон, угол рисунка и номер четверти меняются от кубика к кубику. С новой визуальной памятью сеть дала <b class="stat">{totals["registered"]} из 120</b> верных ответов. Со стандартной схемой получилось {totals["control"]} из 120.</p>
    <p>Выберите стол. Точкой отмечены сцены с ошибками. Нажмите на команду, чтобы увидеть выход ACT и ответ контрольной модели.</p>
    <small>Зелёные клетки обозначают доступные части, золотая клетка показывает первую цель. Верный ответ требует точного состава, количества и допустимой цели или остановки. Во всех случаях проверяется первый такт без движения робота.</small>
    {"".join(radio)}<nav>{"".join(tabs)}</nav>{"".join(slides)}
    <small>Четыре числа цели означают номер части, сторону в памяти рисунка, поворот и клетку. Отсчёт с нуля, порядок клеток слева направо по строкам. На каждой паре кадров показаны шесть независимых запусков с чистой памятью.</small>
    <footer><small>Проверенные хеши 40 изображений. Исходные углы и кадры для каждой команды одни и те же. Ответы сохранены при испытании. Файл работает без подключения к сети.<br>SHA-256 весов {result["weights"]}<br>SHA-256 журнала {sha((ROOT / "u335/results.json").read_bytes())}</small></footer>
    </main></html>"""
    assert (
        text.count("<details>") == 120
        and text.count("<img ") == 40
        and text.count(" checked>") == 1
        and "<script" not in text
    )
    dest.write_text(text)
    print(
        "verified views",
        40,
        "predictions",
        120,
        "sha",
        sha(dest.read_bytes()),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    render(ap.parse_args().dest)
