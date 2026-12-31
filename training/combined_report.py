"""One standalone page with all ten scored cross-kit trials and the ACT audit."""

import argparse
from pathlib import Path

import numpy as np

from evaluate import checksum
from library_series import CROSS
from training.closed_mount import RandomMount
from training.kit_report import EXTRA, STYLE, audit_panel, detail, read, series
from trio_scene import TrioSim


def build(folder, audit, output):
    plan, rows, check = series(folder, CROSS)
    if check["full"] != check["successes"] or not all(r["count"] == 4 for r in rows):
        raise ValueError("Incomplete kit in cross test")
    sha = plan["frozen"]["checkpoints/library/k62.pt"]
    fruits = sum(r["label"] < 6 and r["success"] for r in rows)
    dogs = check["successes"] - fruits
    total = sum(len(r["placed"]) for r in rows)
    links = "".join(
        f'<a href="#cases-{i}" class="{"good" if r["success"] else "bad"}">{i + 1:02} {"✓" if r["success"] else "✗"}</a>'
        for i, r in enumerate(rows)
    )
    verdict = (
        "Порог достигнут" if check["full"] >= plan["required"] else "Порог не достигнут"
    )
    body = [
        f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>SO-101 · K62 · Полные сборки в MuJoCo</title><style>{STYLE}{EXTRA}</style><main><header>
    <p>SO-101 &nbsp; / &nbsp; MuJoCo &nbsp; / &nbsp; K62</p>
    <h1>{check["full"]}/10 полных сборок</h1>
    <p>{verdict} · Фрукты {fruits}/6 · Собаки {dogs}/4 · В допуске {total}/40 деталей</p>
    <nav><a href="#cases">Десять раскладок</a><a href="#control">Два кадра и шесть команд</a></nav></header>
    <section><h2>Что проверено</h2>
    <p>Десять новых случайных раскладок. В каждой сцене одна команда, четыре кубика и до 5000 команд приводам. Приёмка требует восемь полных сборок. Каждая часть должна быть на своём месте в пределах 2 мм, с верной гранью, поворотом до 5° и наклоном до 3°. Нужны правильные запросы к ACT, отвод руки, сигнал STOP и ещё 30 тактов покоя.</p>
    <p>Сеть KitBrain видит команду и верхний RGB. Она выбирает место сборки и цель. ACT получает цель, RGB с кисти, углы и память. Для выбора переворота ACT использует общую оценку и сравнение с образцами текущей части. Итоговые шесть команд даёт нейронный декодер. В серии {check["network_pairs"]} вызовов каждой сети и {check["commands"]} отправок. Ограничители сработали на {check["clipped"]} тактах, максимальная разница {max(check["max_clip_rad"]):.6f} рад.</p>
    <aside>Рисунки и порядок сторон известны. Место сборки выбирает сеть, крепление и начальная поза руки фиксированы. Меняются ракурс, освещение, расположение и ориентации кубиков. Способность к сборке произвольных новых иллюстраций и работа на физическом столе этой серией не установлены.</aside></section>
    <section id="cases"><h2>Результаты по сценам</h2><nav>{links}</nav>
    <p>Seed <code>{plan["seed"]}</code></p><p>SHA256 весов <code>{sha}</code></p>
    <p>Индексы деталей и граней начинаются с нуля. В скобках указан такт принятия решения. Каждый журнал проверен повторной интеграцией команд в полной динамике.</p></section>"""
    ]
    env = TrioSim()
    rig = RandomMount(env)
    try:
        for i, row in enumerate(rows):
            path = folder / f"{i:02}.npz"
            if row["index"] != i or checksum(path) != row["trace_sha256"]:
                raise ValueError(f"Trace mismatch {i}")
            with np.load(path) as trace:
                if i == audit["episode"]:
                    panel = audit_panel(env, rig, row, trace, audit)
                body.append(detail(env, rig, row, trace, "cases"))
    finally:
        env.close()
    body.extend([panel, "</main></html>"])
    output.write_text("".join(body), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--audit", type=Path, default=Path("experiments/library/results/k62-tick.json")
    )
    args = cli.parse_args()
    build(args.folder, read(args.audit), args.output)
