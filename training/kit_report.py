"""Offline case browser for one policy, generated from verified series only."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np

from evaluate import checksum
from floating_report import STYLE
from library_scene import LibrarySim, configure_foreign
from robust_report import frame
from training.closed_mount import RandomMount
from trio_scene import TrioSim

EXPTS = Path("experiments/library/results")
EXTRA = """
header p{max-width:70ch} header a{color:#c6f7ed}.wide{overflow:auto}
summary{padding:9px 0;font-weight:650}summary small{font-weight:400}
aside{padding:14px;background:#eff6f5;border-radius:10px}
td,th{white-space:nowrap}th{font-size:.9em}nav .bad{border-color:currentColor}
figure{max-width:480px}figcaption{text-align:center;margin-top:4px}
"""


def read(path):
    return json.loads(path.read_text())


def series(path, kind):
    plan, score, check = [
        read(path / (key + ".json")) for key in ("plan", "results", "verified")
    ]
    rows = score["trials"]
    if not (
        plan["distribution"] == check["distribution"] == kind
        and plan["acceptance"]
        and check["seed"] == plan["seed"]
        and check["successes"] == score["successes"] == sum(r["success"] for r in rows)
        and check["replayed"] == len(rows) == 10
        and check["commands"] == sum(r["steps"] for r in rows)
        and score["complete"]
    ):
        raise ValueError(f"Unverified series {path}")
    return plan, rows, check


def picture(rgb, label):
    return (
        f"<figure>{frame(rgb, label)}<figcaption>{escape(label)}</figcaption></figure>"
    )


def render(env, rig, row, trace, tick, cameras):
    env.bind([item["identity"] for item in row["cards"]])
    env.data.qpos[:] = trace["qpos"][tick]
    rig.vary(row["seed"], row["index"], shifted=True)
    views = env.frames(cameras)
    if tick >= 0:
        for i, camera in enumerate(cameras):
            h = hashlib.sha256(views[camera].tobytes()).hexdigest()
            if trace["sha256"][tick, i] != h:
                raise ValueError("RGB mismatch")
    return views


def audit_panel(env, rig, row, trace, audit):
    sample = next(x for x in audit["examples"] if x["tick"] == 54)
    t = sample["tick"]
    views = render(env, rig, row, trace, t, ["top", "wrist"])
    for camera, rgb in views.items():
        if hashlib.sha256(rgb.tobytes()).hexdigest() != sample[camera + "_sha256"]:
            raise ValueError("Audit and recording differ")
    np.testing.assert_array_equal(trace["raw"][t], sample["network"])
    np.testing.assert_array_equal(trace["action"][t], sample["sent"])
    table = "".join(
        f"<tr><td>{i + 1}</td><td>{q:.7f}</td><td>{raw:.7f}</td><td>{actual:.7f}</td><td>{other:.7f}</td></tr>"
        for i, (q, raw, actual, other) in enumerate(
            zip(
                sample["q"],
                sample["network"],
                sample["sent"],
                sample["swap_wrist_with_tick_0"],
                strict=True,
            )
        )
    )
    calls = escape("\n".join(sample["calls"]))
    k, effect = max(audit["wrist_54_follow_up"], key=lambda x: x[1])
    part, side, yaw, cell = sample["goal"]
    return f"""<section id="control"><h2>Один такт управления</h2>
    <p>Первая полная сцена, такт 54. Команда «{escape(row["command"])}» Мозг удерживает цель для части {part}, грань {side}, поворот {yaw}, клетка {cell}.</p>
    <div class="pair">{picture(views["top"], "RGB сверху · KitBrain")}{picture(views["wrist"], "RGB с кисти · KitACT")}</div>
    <div class="wide"><table><thead><tr><th>Сустав</th><th>Вход, рад</th><th>Выход ACT</th><th>Передано</th><th>Замена RGB</th></tr></thead><tbody>{table}</tbody></table></div>
    <p>В последней колонке только кадр кисти заменён кадром нулевого такта. В следующие 30 тактов обеим копиям сети вернули одни и те же реальные входы из журнала. Максимальная разница команд составила {effect:.6f} рад на такте {k}. До приводов дошли только команды исходной сети с ограничением по допустимым углам.</p>
    <details><summary>Все зафиксированные вызовы и слои на такте 54</summary><pre>{calls}</pre></details></section>"""


def parts(ids):
    return ", ".join(map(str, ids)) or "∅"


def detail(env, rig, row, trace, name):
    i = row["index"]
    initial = render(env, rig, row, trace, 0, ["top"])["top"]
    np.testing.assert_array_equal(initial, trace["top0"])
    end = render(env, rig, row, trace, -1, ["top"])["top"]
    seq = " → ".join(
        f"{p[0]} ({t})" if p else f"STOP ({t})" for t, _, p in row["decisions"]
    )
    table = []
    for c in row["cards"]:
        if c["wanted"]:
            table.append(
                f"""<tr><td>{c["part"]}</td><td>{c["face"]}</td><td>{c["center_mm"]:.2f}</td><td>{c["yaw_deg"]:.2f}°</td><td>{"Да" if c["success"] else "Нет"}</td></tr>"""
            )
    table = (
        '<div class="wide"><table><thead><tr><th>Часть</th><th>Грань</th><th>Ошибка, мм</th><th>Поворот</th><th>Зачтена</th></tr></thead><tbody>'
        + "".join(table)
        + "</tbody></table></div>"
        if table
        else "<p>В этой сцене нет подходящих частей.</p>"
    )
    status, cls = ("Зачёт", "good") if row["success"] else ("Не зачтено", "bad")
    checks = [
        ("Рука отведена", row["withdrawn"]),
        ("Чужие детали остались на месте", row["others_untouched"]),
        ("Все запросы допустимы", row["correct_queries"]),
        ("Сеть подала STOP", row["stopped"]),
    ]
    text = " · ".join(f"{label} {'✓' if ok else '✗'}" for label, ok in checks)
    return f"""<article id="{name}-{i}"><div class="row"><h3>{i + 1:02} · {escape(row["command"])}</h3>
    <strong class="{cls}">{status} · {len(row["placed"])}/{row["count"]} деталей</strong></div>
    <div class="pair">{picture(initial, "Первый кадр")}{picture(end, "После 30 тактов покоя")}</div>
    <p>На столе нужны части {parts(row["available"])}. Сеть нашла {parts(row["predicted"])}. Голова количества выдала {row["number"]}.</p>
    <p><b>Выбор сети</b> &nbsp; {seq} · {row["steps"]} команд.</p>
    <details><summary>Точность, свет и события</summary>{table}
    <p>{text}</p><small>Яркость {100 * row["conditions"]["brightness"]:.0f}%, азимут света {row["conditions"]["azimuth"]:.1f}°. Ограничитель сработал на {row["clipped_ticks"]} тактах. Индекс в журнале {i}.</small></details>
    <small><a href="#{name}">К списку сцен</a></small></article>"""


def build(full, mixed, audit, out, fruits=None):
    novel = read(mixed / "plan.json")["distribution"] == "library-open-v1"
    trio = read(mixed / "plan.json")["distribution"] == "library-trio-mixed-v1"
    weights = [k for k in read(full / "plan.json")["frozen"] if k.endswith(".pt")]
    model = escape(Path(weights[0]).stem.upper())
    title_note = (
        "У всех посторонних деталей новые абстрактные узоры. "
        if novel
        else "Посторонние детали взяты из второго знакомого комплекта. "
    )
    if trio:
        title_note = "Посторонние детали из двух других комплектов. "
    held = (
        series(
            full,
            "library-dogs-v1"
            if trio
            else "library-fruits-v1"
            if novel
            else "library-full-v1",
        ),
        series(
            mixed,
            "library-trio-mixed-v1"
            if trio
            else "library-open-v1"
            if novel
            else "library-mixed-v1",
        ),
    )
    if held[0][0]["frozen"] != held[1][0]["frozen"]:
        raise ValueError("Different policies or assets")
    folders = [full, mixed]
    names = ["full", "mixed"]
    titles = ["Полные наборы", "Подмены"]
    if fruits is not None:
        if not trio:
            raise ValueError("The third series is for the three-collection test")
        additional = series(fruits, "library-fruits-v1")
        baseline = additional[0]["frozen"]
        shared = held[0][0]["frozen"]
        if weights[0] not in baseline or any(
            shared.get(name) != digest for name, digest in baseline.items()
        ):
            raise ValueError("Different controller in the fruit test")
        folders.append(fruits)
        names.append("fruit")
        titles = ["Все шесть собак", "Подмены", "Все шесть фруктов"]
        title_note = (
            "В первой серии шесть собак, два фрукта и две сказки. Во второй "
            "столько же запросов с подменами. В третьей шесть фруктов и четыре сказки. "
        )
        held += (additional,)
    scores = [x[2]["successes"] for x in held]
    calls = sum(x[2]["network_pairs"] for x in held)
    actions = sum(x[2]["commands"] for x in held)
    headline = (
        f"{scores[0]}/10 полных сборок<br>{scores[1]}/10 заданий с подменами"
        if fruits is None
        else f"{scores[0]}/10 · серия с собаками<br>{scores[1]}/10 · неполные наборы"
        f"<br>{scores[2]}/10 · серия с фруктами"
    )
    menu = "".join(
        f'<a href="#{key}">{text}</a>' for key, text in zip(names, titles, strict=True)
    )
    body = [
        f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SO-101 · {model} · Испытания MuJoCo</title><style>{STYLE}{EXTRA}</style><main><header>
    <p>SO-101 &nbsp; / &nbsp; MuJoCo &nbsp; / &nbsp; {model}</p><h1>{headline}</h1>
    <p>{title_note}Запрашиваемые рисунки знакомы модели.</p>
    <p>Каждому из {actions:,} действий предшествовали два кадра и вызов обеих сетей. Всего {calls:,} пар вызовов, включая остановки. Все серии повторно проверены по журналам команд.</p>
    <nav>{menu}<a href="#control">Кадр и шесть команд</a></nav></header>
    <section><h2>Как читать результат</h2><p>KitBrain получает команду и верхний RGB, выбирает место сборки и одну деталь. KitACT получает цель, RGB кисти и углы суставов. Обе сети хранят память. В скобках указаны такты выбора. Номера частей идут слева направо, начиная с нуля в верхнем ряду.</p>
    <p>В зачёт идут только правильные грани при ошибке центра до 2 мм, поворота до 5° и наклона до 3°. Нужны верная оценка комплекта, правильные запросы, отвод руки и самостоятельная остановка. Чужой кубик нельзя поднять на 5 мм или сместить более чем на 2 мм. При 0/0 требуется распознать отсутствие частей и остановиться.</p>
    <aside>Обучены {"три комплекта и 18 команд" if trio else "два комплекта и 12 команд"}. Состав и место выбираются по первому наблюдению. Качество установки проверяется по следующим кадрам. На новых рисунках, с другим расположением скрытых граней или на физической руке этот результат не проверен.</aside></section>"""
    ]
    env = TrioSim() if trio else LibrarySim()
    rig = RandomMount(env)
    original = env.model.tex_data.copy() if novel else None
    try:
        for folder, (plan, rows, check), name, title in zip(
            folders,
            held,
            names,
            titles,
            strict=True,
        ):
            if name == "fruit":
                env.close()
                rig = env = None
                env = LibrarySim()
                rig = RandomMount(env)
            links = "".join(
                f"""<a class="{"good" if row["success"] else "bad"}" href="#{name}-{i}">{i + 1:02} {"✓" if row["success"] else "✗"}</a>"""
                for i, row in enumerate(rows)
            )
            done = sum(len(r["placed"]) for r in rows)
            total = sum(r["count"] for r in rows)
            body.append(f"""<section id="{name}"><h2>{title} · {check["successes"]}/10</h2>
            <p>Детали {done}/{total} · Состав {check["inventory"]}/10 · Остановки {check["stopped"]}/10</p>
            <nav>{links}</nav><p>Seed <code>{plan["seed"]}</code></p></section>""")
            for i, row in enumerate(rows):
                if name == "mixed" and novel:
                    env.model.tex_data[:] = original
                    if (
                        configure_foreign(env, row["seed"], i, row["label"])
                        != row["foreign_art"]
                    ):
                        raise ValueError("Incorrect artwork for report")
                path = folder / f"{i:02}.npz"
                if checksum(path) != row["trace_sha256"] or row["index"] != i:
                    raise ValueError("Trace mismatch")
                with np.load(path) as trace:
                    if name == "full" and i == audit["episode"]:
                        panel = audit_panel(env, rig, row, trace, audit)
                    body.append(detail(env, rig, row, trace, name))
    finally:
        if env is not None:
            env.close()
    body.extend([panel, "</main></html>"])
    out.write_text("".join(body), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("full", type=Path)
    cli.add_argument("mixed", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--audit", type=Path, default=EXPTS / "k22-tick.json")
    cli.add_argument("--fruits", type=Path)
    args = cli.parse_args()
    build(args.full, args.mixed, read(args.audit), args.output, args.fruits)
