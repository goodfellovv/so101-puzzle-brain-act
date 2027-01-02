"""Portable record of six-camera-view enrollment. Runs without PyTorch."""

import argparse
import base64
import hashlib
import json
import re
from html import escape
from pathlib import Path

from scan_box import SHOTS

INPUT = Path("outputs/unseen")
CAPTIONS = ("верх", "низ", "справа", "слева", "сзади", "спереди")
PARTS = ("↖", "↗", "↙", "↘")
TITLES = {
    "kitchen": "Посуда",
    "islands": "Острова",
    "birds": "Птицы",
    "forest": "Лес",
    "garden": "Цветы",
    "music": "Инструменты",
    "ocean": "Море",
    "toys": "Игрушки",
    "transport": "Транспорт",
    "zoo": "Зоопарк",
}


def read(p):
    return json.loads(p.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def panels(folder, expected):
    p = read(folder / "plan.json")
    rows = read(folder / "results.json")
    views = read(folder / "photos.json")
    assert len(views) == rows["summary"]["boxes"]
    score = 0
    hits = 0
    rejected = 0
    pieces = []
    for i, (truth, r, shots) in enumerate(
        zip(p["cases"], rows["trials"], views, strict=True)
    ):
        name = r["name"]
        assert name == truth["name"] and r["index"] == i
        labels = read(Path("experiments/unseen/cards") / (name + ".json"))
        guess = r["normal"]
        good = guess["accepted"]
        tested = sum(not j["accepted"] for j in r["negative"])
        rejected += tested
        tiles = []
        matched = 0
        for side, (shot, short) in enumerate(zip(shots, SHOTS, strict=True)):
            assert shot["name"] == short
            jpg = (folder / f"{i:02}" / (short + ".jpg")).read_bytes()
            assert digest(jpg) == shot["sha256"]
            expected.append(shot["sha256"])
            data = base64.b64encode(jpg).decode()
            details = []
            for b in range(4):
                result = guess["candidate"][b][side]
                valid = truth["layout"][b][side] == result
                matched += valid
                pic, part, turn = result
                score0 = guess["similarity"][b * 6 + side]
                lead = guess["margin"][b * 6 + side]
                marker = "" if valid else ' class="wrong"'
                details.append(
                    f"<li{marker}><b>{b + 1} {PARTS[part]}</b> {escape(labels[pic][0])} · {90 * turn}°<small>сходство {score0:.3f} · отрыв {lead:.3f}</small></li>"
                )
            title = CAPTIONS[side]
            tiles.append(
                f'<article><h3>{short.upper()} · {title}</h3><img width="320" height="320" alt="Вид {title}" src="data:image/jpeg;base64,{data}"><ol>{"".join(details)}</ol></article>'
            )
        assert matched == r["correct"]
        score += matched
        hits += good and matched == 24
        status = "принято" if good else "требуется пересъёмка"
        label = f"{folder.name.upper()} / {i:02}"
        opened = " open" if folder.name == "u347" and i == 0 else ""
        issues = " · ".join(escape(s) for s in guess["issues"])
        pieces.append(
            f"<details{opened}><summary>{label} &nbsp; {TITLES[name]} · {matched}/24 · {status}</summary><p>{tested}/2 верных отказов на испорченных входах. {issues}</p><div>{''.join(tiles)}</div></details>"
        )
    stats = rows["summary"]
    assert (score, hits, rejected) == (
        stats["correct"],
        stats["complete"],
        stats["rejected"],
    )
    return (
        f"<h2>{folder.name.upper()} · {hits}/{len(views)} точных комплектов · {score}/{24 * len(views)} наклеек</h2><p>Seed <code>{p['seed']}</code>. Правильные отказы при подменах {rejected}/{2 * len(views)}.</p>"
        + "".join(pieces)
    )


STYLE = """
*{box-sizing:border-box}body{max-width:1120px;padding:24px;margin:auto;background:#f2f1e9;color:#142933;font:16px/1.5 system-ui,sans-serif}
header{background:#102e36;color:#fff;padding:22px;border-radius:16px}header b{color:#92dfc5;letter-spacing:1px}
h1{font-size:clamp(23px,3vw,34px);line-height:1.15}h2{font-size:20px;margin:32px 0 0}
summary{font-weight:bold;font-size:17px;padding:11px;cursor:pointer}details{background:white;border-radius:12px;padding:6px;margin:9px 0}
details[open] summary{color:#066554}details p{margin:0 12px 12px}summary:focus-visible{outline:2px solid #086d64}
div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(296px,100%),1fr));gap:10px}
article{background:#f8faf8;border-radius:10px;padding:10px}img{width:100%;height:auto;border-radius:8px;display:block}
h3{margin:0 0 8px}ol{list-style-type:none;margin:0;padding:0}li{margin:5px 0;background:#e4efe9;padding:5px 9px;border-radius:7px}
small{font-variant-numeric:tabular-nums;display:block;color:#41615f}.wrong{background:#ffd1ca}code{overflow-wrap:anywhere}
@media(max-width:550px){body{padding:10px}summary{font-size:15px}}
"""


def gallery(destination):
    expected = []
    panels_html = "".join(panels(INPUT / k, expected) for k in ("u347", "u348"))
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SO-101 · Регистрация кубиков</title><style>{STYLE}</style><body>
<header><b>SO-101 / MUJOCO</b><h1>Как робот запоминает новую коробку</h1>
Шесть снимков перед работой. У каждого кубика своё место при съёмке, а на рабочем столе кубики можно перемешать. Модель сравнивает каждый вид с образцами всех частей в четырёх поворотах. Здесь показана только регистрация.</header>
<p>Откройте строку для просмотра. Кубики 1–4 пронумерованы слева направо, начиная с верхнего ряда фотографии. Стрелка указывает четверть целевой картинки, угол показывает поворот наклейки против часовой стрелки. Ошибочные ответы выделены красным.</p>
<p>Сходство и отрыв от второго варианта вычисляются на признаках двух сетей. Пороги равны 0,65 и 0,02. Также проверяются отсутствие повторов и наличие шести разных рисунков на каждом кубике. В U347 контрольные подмены включают повтор снимка и белую грань, в U348 повтор снимка и постороннюю деталь.</p>
{panels_html}</body></html>"""
    destination.write_text(page)
    embedded = re.findall(r'data:image/jpeg;base64,([^"]+)', destination.read_text())
    assert [digest(base64.b64decode(v, validate=True)) for v in embedded] == expected
    print("verified photos", len(embedded), "bytes", destination.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    gallery(p.parse_args().destination)
