"""Offline gallery for an unmarked evaluation. Render final states, never call the policy."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np

from floating_scene import remove_tape
from pixel_render import PixelSim
from robust_report import frame, numbers
from robust_scene import Rig

STYLE = """
*{box-sizing:border-box}body{font:16px/1.48 system-ui,sans-serif;color:#142e36;background:#f0f3f2;margin:0}
main{width:min(990px,95vw);margin:1rem auto 3rem}header,section,article{background:white;border-radius:16px;padding:clamp(12px,3vw,26px);margin-bottom:18px}
header{background:#123544;color:white}h1{font-size:clamp(27px,4vw,48px);line-height:1.13}
h1,h2,h3{letter-spacing:-.03em;margin:0 0 .45rem}section p,article p{margin:.65rem 0}code{overflow-wrap:anywhere}
img{display:block;width:100%;height:auto;border-radius:8px}figure{margin:0}figcaption,small{font-size:14px;color:#49626b}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,285px),1fr));gap:15px}
.good{color:#006953}.bad{color:#a03922}.row{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:6px}
nav{display:flex;flex-wrap:wrap;gap:8px}nav a{border:1px solid currentColor;padding:.45em .7em;border-radius:6px;text-decoration:none}
a{color:#14645c}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;margin-top:8px}td,th{text-align:left;padding:.43rem;border-bottom:1px solid #dfe9e8}
details{margin-top:12px}summary{cursor:pointer;color:#115e57}pre{overflow:auto;background:#edf5f2;padding:1rem;font-size:14px;border-radius:8px}
@media print{article,section{break-inside:avoid}header{color:black;background:white}nav{display:none}}
"""


def main(folder, verification, output):
    plan = json.loads((folder / "plan.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    audit = json.loads(verification.read_text())
    rows = result["trials"]
    current = "wrist_54_follow_up" in audit
    code_branch = "autonomous-vla" if current else "neural-free-assembly"
    focus = 54 if current else 270
    sample = next(v for v in audit["examples"] if v["tick"] == focus)
    violations = audit.get("violations", [])
    warning = ""
    if violations:
        cases = ", ".join(
            f"{v['index']:02} / {v['tick']} ({escape(v['detail'])})" for v in violations
        )
        warning = f'<p class="bad"><b>Строгая проверка журнала не пройдена.</b> Приведён физический счёт. Мозг сообщил о пропуске, сохранив прежнюю деталь. Эпизод и такт — {cases}.</p>'
    note = ""
    if current:
        effect = max(d for _, d in audit["wrist_54_follow_up"])
        note = f"<p>При замене только кадра 54 и дальнейшем предъявлении тех же кадров и углов в течение 30 тактов максимальное расхождение команд достигло {effect:.4f} рад. Это сравнение двух нейросетевых выходов с одинаковыми наблюдениями после вмешательства. Вторая последовательность не передавалась приводам.</p>"
    assert (
        plan["distribution"] == "floating-v1" and result["complete"] and len(rows) == 10
    )
    assert audit["seed"] == plan["seed"] and audit["successes"] == result["successes"]
    frames = []
    nav = []
    totals = sum(c["success"] for row in rows for c in row["cells"])
    s = PixelSim()
    remove_tape(s)
    rig = Rig(s)
    try:
        for i, row in enumerate(rows):
            assert row["index"] == i
            with np.load(folder / f"{i:02}.npz") as z:
                q = z["qpos"]
                s.data.qpos[:] = q[0]
                rig.apply(plan["conditions"][i])
                np.testing.assert_array_equal(s.frames(["top"])["top"], z["top0"])
                initial = frame(z["top0"], "Первый кадр сверху")
                s.data.qpos[:] = q[-1]
                rig.apply(plan["conditions"][i])
                end = frame(s.frames(["top"])["top"], "Итог после 30 тактов покоя")
                if i == audit["episode"]:
                    s.data.qpos[:] = q[focus]
                    rig.apply(plan["conditions"][i])
                    images = s.frames(["top", "wrist"])
                    for name, rgb in images.items():
                        assert (
                            hashlib.sha256(rgb.tobytes()).hexdigest()
                            == sample[name + "_sha256"]
                        )
                    top = frame(images["top"], "Вход мозга")
                    wrist = frame(images["wrist"], "Вход ACT")
            x, y = np.array(row["site"]) * 1000
            status, css = (
                ("Собрано", "good")
                if row["success"]
                else ("STOP без сборки" if row["stopped"] else "Лимит команд", "bad")
            )
            n = sum(c["success"] for c in row["cells"])
            nav.append(f'<a href="#e{i}" class="{css}">{i:02} · {n}/4</a>')
            cells = []
            for j, cell in enumerate(row["cells"]):
                ok = cell["success"]
                cells.append(f"""<tr><td>{j}</td><td>{cell["center_error_mm"]:.3f}</td>
                <td>{cell["yaw_error_deg"]:.2f}</td><td class="{"good" if ok else "bad"}">{"Да" if ok else "Нет"}</td></tr>""")
            frames.append(f"""<article id="e{i}"><div class="row"><h2>{i:02} · {escape(row["command"])}</h2>
            <b class="{css}">{status} · {n}/4</b></div>
            <p>Центр от мозга ({x:.2f}, {y:+.2f}) мм &nbsp; · &nbsp; {row["steps"]} команд &nbsp; · &nbsp; свет ×{plan["conditions"][i]["brightness"]:.2f}</p>
            <div class="pair"><figure>{initial}<figcaption>Стартовый кадр сети</figcaption></figure>
            <figure>{end}<figcaption>После 30 тактов без новых команд</figcaption></figure></div>
            <details><summary>Ошибки по клеткам</summary><table><thead><tr><th>Клетка</th><th>Центр, мм</th><th>Поворот, °</th><th>Зачёт</th></tr></thead>
            <tbody>{"".join(cells)}</tbody></table></details></article>""")
    finally:
        s.close()
    calls = escape("\n".join(sample["calls"]))
    span = result["successful_span_mm"]
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:">
    <title>SO-101 · Сборка без разметки</title><style>{STYLE}</style><main><header>SO-101 &nbsp; / &nbsp; MuJoCo &nbsp; / &nbsp; Две сети
    <h1>Сборка без разметки</h1>
    <p>{result["successes"]} из 10 полных сборок. В допуске {totals} из 40 клеток. Среди завершённых сборок размах координат выбранного центра составил {span[0]:.1f} мм по X и {span[1]:.1f} мм по Y.</p>
    Seed <code>{plan["seed"]}</code></header>
    <section><h2>Как читать результат</h2><p>Мозг выбирает центр картинки по первому верхнему кадру. На столе нет рамки. ACT получает цель вместе с этим центром, кадр кисти и углы суставов. При проверке центр остаётся тем же, даже если весь фрукт сдвинут.</p>
    <p>Допуски для каждой детали — 2 мм по положению, 5° по повороту и 3° по наклону. Нужны правильная грань, опора, отвод руки, самостоятельный STOP и устойчивость через 30 тактов. Лимит 5000 команд. Ракурсы и освещение меняются между эпизодами. Проверена только симуляция.</p>
    {warning}<nav>{"".join(nav)}</nav></section>{"".join(frames)}
    <section><h2>Один такт управления</h2>
    <p>Эпизод {audit["episode"]:02}, такт {focus}. «{escape(sample["command"])}» Мозг выдал <code>{escape(sample["event"])}</code>. Кубик, грань, поворот и клетка — <code>{sample["goal"]}</code>.</p>
    <div class="pair"><figure>{top}<figcaption>Кадр мозга</figcaption></figure><figure>{wrist}<figcaption>Кадр ACT</figcaption></figure></div>
    <pre>Измерено   {numbers(sample["q"])}
ACT        {numbers(sample["network"])}
Приводы    {numbers(sample["sent"])}</pre>
    <p>В радианах. При контрольной замене одного кадра кисти на начальный без изменения измеренных углов и памяти максимальное отличие команд составило {sample["max_difference_rad"]:.6f} рад. Изменённый выход в руку не отправлялся.</p>
    {note}<details><summary>Вызовы проекта и нейронных слоёв на этом такте</summary><pre>{calls}</pre></details>
    <p>Проверено {audit["commands"]} команд в повторе физики. Пересчитаны кадры и выходы за {audit["predictions"]} тактов в эпизоде {audit["episode"]:02}.</p>
    <a href="https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/{code_branch}">Код, методика и результаты</a></section></main></html>"""
    output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "verification", "output"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
