"""Portable, script-free inspection of archived camera frames and one control tick."""

import argparse
import base64
import hashlib
import io
import json
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import checksum
from library_series import VARIETY, kit_at
from reference_scene import ReferenceSim, sources
from training.closed_mount import RandomMount


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def photograph(rgb, digest, label):
    if (
        rgb.shape != (240, 320, 3)
        or hashlib.sha256(rgb.tobytes()).hexdigest() != digest
    ):
        raise ValueError(f"Unverified view {label}")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", compress_level=2)
    image = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<figure><img alt="{label}" src="data:image/png;base64,{image}"><figcaption>{label}</figcaption></figure>'


def pictures(folder, rows, plan, ep, tick):
    row = rows[ep]
    kits = [kit_at(plan, i) for i in range(len(rows))]
    kit = kits[ep]
    if any(sources(*k) != r["sources"] for k, r in zip(kits, rows, strict=True)):
        raise ValueError("Artwork mismatch")
    env = ReferenceSim(*kit, public=row["public_scene"])
    try:
        rig = RandomMount(env)
        env.bind([x["identity"] for x in row["cards"]])
        with np.load(folder / f"{ep:02}.npz") as src:
            env.data.qpos[:] = src["qpos"][tick["tick"]]
        rig.vary(row["seed"], ep, shifted=True)
        rgb = env.frames(["top", "wrist"])
        shots = "".join(
            photograph(rgb[k], tick[k + "_sha256"], text)
            for k, text in [("top", "Вход мозга сверху"), ("wrist", "Вход ACT с кисти")]
        )
        return shots, "".join(
            summary(folder, r, env, rig, None if k == kit else k)
            for k, r in zip(kits, rows, strict=True)
        )
    finally:
        env.close()


def table(row):
    headings = ["Сустав", "Датчик", "ACT", "Отправлено", "Подмена RGB"]
    fields = ("q", "network", "sent", "swap_wrist_with_tick_0")
    columns = "".join(f"<th>{h}</th>" for h in headings)
    lines = []
    for i, data in enumerate(zip(*(row[k] for k in fields), strict=True)):
        cells = "".join(f"<td>{x:.8f}</td>" for x in data)
        lines.append(f"<tr><th>{i}</th>{cells}</tr>")
    return f"<div class=scroll><table><thead><tr>{columns}</tr></thead><tbody>{''.join(lines)}</tbody></table></div>"


def summary(folder, row, env, rig, alternate=None):
    index = row["index"]
    path = folder / f"{index:02}.npz"
    if checksum(path) != row["trace_sha256"]:
        raise ValueError(f"Trace {index}")
    with np.load(path) as trace:
        hashes = trace["sha256"]
        last = len(hashes) - 1
        if last != row["steps"] - int(not row["stopped"]):
            raise ValueError(f"Final observation {last} does not match {row['steps']}")
        if f"top{last}" in trace:
            final = trace[f"top{last}"]
        else:
            if alternate is not None:
                env = ReferenceSim(*alternate, public=row["public_scene"])
                rig = RandomMount(env)
            try:
                env.bind([x["identity"] for x in row["cards"]])
                env.data.qpos[:] = trace["qpos"][last]
                rig.vary(row["seed"], index, shifted=True)
                final = env.frames(["top"])["top"]
            finally:
                if alternate is not None:
                    env.close()
        images = photograph(trace["top0"], hashes[0, 0], "Начало") + photograph(
            final, hashes[last, 0], f"Последний вход сети · такт {last}"
        )
    success = row["success"]
    name = "Успех" if success else "Неудача"
    grade = "good" if success else "bad"
    parts = len(row["placed"])
    count = len(row["available"])
    stop = "STOP" if row["stopped"] else "Лимит"
    stationary = "да" if row["others_untouched"] else "нет"
    data = []
    for card in row["cards"]:
        if card["wanted"]:
            data.append(
                f"Деталь {card['part']} · {card['center_mm']:.2f} мм · {card['yaw_deg']:.2f}°"
            )
    return f"""<details>
    <summary><b>{index:02}</b> {escape(row["command"])} <span class="{grade}">{name} · {parts}/{count} · {stop}</span></summary>
    <div class="pair">{images}</div>
    <p>Доступны {row["available"]} · Оценка мозга {row["predicted"]} · На месте {row["placed"]}</p>
    <p>Посторонние в допуске — {stationary}. Отправлено команд — {row["steps"]}.</p>
    <p>{"<br>".join(data)}</p></details>"""


STYLE = """
*{box-sizing:border-box}body{margin:0 auto;padding:24px clamp(15px,4vw,36px) 55px;max-width:980px;background:#f2f4ef;color:#172d39;font:17px/1.53 system-ui}
h1,h2{line-height:1.2;letter-spacing:-.03em}h1{font-size:clamp(28px,5vw,41px);margin:8px 0 14px}h2{margin-top:37px}
header{background:#12363f;color:white;border-radius:20px;padding:clamp(18px,4vw,35px);overflow-wrap:anywhere}header b{color:#7ee9bc;letter-spacing:.07em}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:12px 0}figure{margin:0}img{width:100%;border-radius:8px;display:block}figcaption{font-size:14px;color:#455f66;margin-top:4px}
details{border:1px solid #d5dad6;padding:13px 15px;margin:8px 0;background:white;border-radius:12px}summary{cursor:pointer;font-weight:600}summary b{font:15px monospace;color:#637777;padding-right:6px}summary span{float:right}summary:after{display:block;clear:both;content:""}
.good{color:#006149}.bad{color:#a03926}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font:15px/1.4 monospace;text-align:right}td,th{white-space:nowrap;padding:9px;border-bottom:1px solid #dee5e1}td:nth-child(3){background:#dbf3e7}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}small{overflow-wrap:anywhere}p{margin:12px 0}
@media(max-width:570px){summary span{float:none;display:block;margin-left:20px}.pair{grid-template-columns:1fr}}
"""


def report(folder, name):
    plan = read(folder, "plan")
    audit = read(folder, "control")
    check = read(folder, "verified")
    all_rows = read(folder, "results")
    rows = all_rows["trials"]
    if not (
        len(rows) == check["replayed"] == 10
        and all_rows["successes"] == check["successes"]
    ):
        raise ValueError("Missing or incomplete verification")
    ep = audit["episode"]
    tick = next(x for x in audit["examples"] if x["tick"] == 54)
    a, b, c, d = tick["goal"]
    high = max(difference for _, difference in audit["wrist_54_follow_up"])
    calls = "\n".join(f"{i:03d}  {escape(x)}" for i, x in enumerate(tick["calls"], 1))
    shots, gallery = pictures(folder, rows, plan, ep, tick)
    first, last = sum(len(r["placed"]) for r in rows), sum(r["count"] for r in rows)
    title = "Задания с неполным набором" if last < 40 else "Полные сборки"
    if plan["distribution"] == VARIETY:
        title = "Десять коробок с одними весами"
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SO-101 · {escape(name)} · {title}</title><style>{STYLE}</style>
<header><b>SO-101 &nbsp; / &nbsp; {escape(name)} &nbsp; / &nbsp; MuJoCo</b>
<h1>{title} · {check["successes"]}/10</h1>
В допуске {first} из {last} деталей. Правильно определён состав в {check["inventory"]} из 10 сцен.<br>
<small>Seed {plan["seed"]} · {escape(plan["distribution"])}</small></header>
<h2>Все десять раскладок</h2>
<p>Откройте строку для сравнения верхних кадров. Оценка учитывает STOP, положение и ориентацию каждой доступной детали после успокоения физики. При пустом наборе правильный ответ — остановиться. Индексы начинаются с нуля.</p>
{gallery}
<h2>Такт 54 · опыт {ep}</h2><p>«{escape(tick["command"])}» · Два кадра 320 × 240, проверены по SHA-256.</p>
<div class="pair">{shots}</div>
<p>Мозг выдал <b>{escape(tick["event"])}</b>. В цель ACT входят деталь {a}, грань {b}, поворот {c}, клетка {d}, место сборки и код коллекции.</p>
{table(tick)}
<p>Углы в радианах. Последний столбец получен в отдельном вызове сети с кадром кисти от такта 0. Этот выход не отправлялся в симулятор. Максимальное изменение на такте 54 составило {tick["max_difference_rad"]:.8f} рад. Через память на следующих 30 тактах оно доходило до {high:.6f} рад при одинаковых последующих входах.</p>
<details><summary>Все {len(tick["calls"])} записей трассы вызовов</summary><pre>{calls}</pre></details>
<p>Пересчитаны первые {audit["predictions"]} пар предсказаний этого опыта. В MuJoCo повторно исполнены все {check["commands"]} команд десяти опытов. Трасса включает проектные функции, модули PyTorch и ввод-вывод. Низкоуровневые ядра библиотек в список не входят.</p>
<small>SHA-256 весов {escape(rows[ep]["weights"])}</small></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    markup = report(args.folder, args.name)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(markup)
    print(args.output, markup.count("data:image/png"), "verified images")
