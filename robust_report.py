"""Generate a self-contained offline report using recorded, unedited sensor frames."""

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent / "experiments" / "robust"
ESC = html.escape


def frame(pixels, label):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img src="data:image/png;base64,{encoded}" width="320" height="240" alt="{ESC(label)}">'


def reference(camera, name):
    parts = []
    for mode, desc in (("clean", "Исходная установка"), ("v1", "Изменённые условия")):
        path = ROOT / "views" / f"robust-{mode}-{camera}.png"
        parts.append(frame(np.asarray(Image.open(path)), name + " · " + desc))
    return f"""<article>
    <h3>{name}</h3>
    <div class="stack">{parts[0]}<div class="layer">{parts[1]}</div></div>
    <div class="row"><span>Эталон</span><span class="caption">Другой ракурс</span></div>
    <input type="range" min="0" max="100" value="0" aria-label="Наложение · {name}">
    <label>Сравнить свой снимок <input type="file" accept="image/png,image/jpeg,image/webp"></label>
    <button type="button">Вернуть пример</button><small role="status"></small>
    </article>"""


STYLE = """
*{box-sizing:border-box}body{margin:0;color:#153542;background:#f2f5f2;font:17px/1.53 system-ui,sans-serif}
main{width:min(980px,94%);margin:2rem auto 5rem}header,section{background:white;border:1px solid #dfe5e3;border-radius:20px;margin:18px 0;padding:clamp(16px,4vw,36px)}
header{background:#123544;color:white}header p{color:#cce3e4;margin-bottom:0}
h1,h2,h3{line-height:1.16;margin:0 0 .7em;letter-spacing:-.03em}h1{font-size:clamp(32px,5vw,54px)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:20px}
img{display:block;width:100%;height:auto;border-radius:10px;background:#d9e3df;object-fit:contain;aspect-ratio:4/3}
.stack{position:relative}.layer{position:absolute;inset:0;opacity:0}.layer img{height:100%}
.row{display:flex;justify-content:space-between;font-size:14px}
input[type=range]{width:100%;accent-color:#07756c;margin:12px 0 16px}
input[type=file]{width:100%;display:block;margin:6px 0}button,input::file-selector-button{border:1px solid #a4cdc4;border-radius:8px;color:#114947;background:#e4f6ef;padding:.55rem .8rem;cursor:pointer}
small{display:block;color:#546873;margin-top:.7rem}label{font-size:15px}
figure{margin:0}figcaption{font-size:15px;color:#46605f}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
td,th{padding:.52rem .45rem;border-bottom:1px solid #dce5e3;white-space:nowrap;text-align:left}th{background:#e8f4ef}
.ok{color:#057463}.miss{color:#ab3a17}code{overflow-wrap:anywhere;font-size:.92em}pre{overflow:auto;font-size:14px;background:#ecf3f1;padding:1rem;border-radius:8px}
summary{cursor:pointer;color:#00665b}details{margin-top:1rem}a{color:#02615e}
@media print{body{background:white}header,section{break-inside:avoid}label,button,input{display:none}header,header p{color:black;background:white}}
"""

SCRIPT = """
document.querySelectorAll('article').forEach(box=>{
  const slider=box.querySelector('input[type=range]'), file=box.querySelector('input[type=file]');
  const layer=box.querySelector('.layer'), target=layer.querySelector('img'), original=target.src;
  const caption=box.querySelector('.caption'), status=box.querySelector('small');
  const update=()=>{layer.style.opacity=slider.value/100};
  slider.oninput=update;
  let url=null;
  function reset(){
    if(url)URL.revokeObjectURL(url);
    url=null; target.src=original; caption.textContent='Другой ракурс'; file.value='';
    status.textContent=''; slider.value=0; update();
  }
  file.onchange=()=>{
    const f=file.files[0]; if(!f)return;
    if(url)URL.revokeObjectURL(url);
    const src=url=URL.createObjectURL(f), probe=new Image();
    probe.onload=()=>{
      if(src!==url)return;
      target.src=src; caption.textContent='Свой снимок'; slider.value=50; update();
      status.textContent=probe.width*3===probe.height*4?'Формат кадра 4×3.':'Соотношение сторон отличается от 4×3. Поля оставлены для сравнения.';
    };
    probe.onerror=()=>{if(url===src){reset();status.textContent='Не удалось открыть снимок.'}};
    probe.src=src;
  };
  box.querySelector('button').onclick=reset;
});
"""


def numbers(values):
    return " ".join(f"{v: .6f}" for v in values)


def build(folder, verification, output):
    plan = json.loads((folder / "plan.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    trace = json.loads(verification.read_text())
    assert result["complete"] and len(result["trials"]) == trace["episodes"] == 10
    assert trace["seed"] == plan["seed"] and trace["successes"] == result["successes"]
    parts = []
    frames = []
    total = 0
    for i, t in enumerate(result["trials"]):
        spec = plan["conditions"][i]
        with np.load(folder / f"{i:02}.npz") as z:
            views = frame(z["top0"], f"Старт {i:02}")
        count = sum(x["success"] for x in t["cells"])
        total += count
        status, css = (
            ("Собрано", "ok")
            if t["success"]
            else ("Ранний STOP" if t["stopped"] else "Лимит", "miss")
        )
        fruit = ESC(plan["fruits"][i])
        tilt = [" / ".join(f"{n:+.1f}" for n in r) for r in spec["tilt"]]
        light = spec["brightness"]
        parts.append(f"""<tr><td>{i:02}</td><td>{fruit}</td><td>×{light:.2f}</td>
        <td>{tilt[0]}</td><td>{tilt[1]}</td><td>{t["steps"]}</td><td>{count}/4</td><td class="{css}">{status}</td></tr>""")
        frames.append(
            f"<figure>{views}<figcaption>{i:02} · {fruit} · свет ×{light:.2f}</figcaption></figure>"
        )
    ep = trace["episode"]
    event = next(e for e in trace["examples"] if e["tick"] == 270)
    with np.load(folder / f"{ep:02}.npz") as z:
        top = frame(z["top270"], "Вход мозга")
        wrist = frame(z["wrist270"], "Вход ACT")
    calls = ESC("\n".join(event["calls"]))
    page = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:">
    <title>SO-101 · свет и ракурс</title><style>{STYLE}</style>
    <main><header>SO-101 &nbsp; / &nbsp; MuJoCo &nbsp; / &nbsp; Две RGB-камеры
    <h1>{result["successes"]} из 10 полных сборок</h1>
    <p>{total} из 40 клеток в допуске. Шесть фруктов. Новый случайный свет и ракурс обеих камер в каждом эпизоде. Перенос на физическую руку ещё не проверялся.</p></header>
    <section><h2>Как выставить камеры</h2>
    <p>Сначала показан исходный кадр симуляции. Сдвиньте ползунок вправо, чтобы увидеть тот же стол при изменённой съёмке. Можно наложить свой снимок на эталон. Файл остаётся в браузере.</p>
    <div class="grid">{reference("top", "Верхняя камера")}{reference("wrist", "Камера кисти")}</div>
    <p>Сравните рамку цели и видимый край руки сверху, силуэт пальцев и край стола на кисти. Кубики могут лежать иначе. Поле зрения по вертикали 30° и 60° соответственно. Модель получает RGB 320×240.</p>
    <p>Именно в начале эпизода обе сети оценивают условия и запоминают их. Важны исходная поза, масштаб, место крепления и видимый фон. При изменении камеры между опытами сбрасывайте память обеих сетей. Это визуальное сравнение для настройки, оно не измеряет точность позиционирования.</p></section>
    <section><h2>Десять новых раскладок</h2><p>Seed <code>{plan["seed"]}</code></p>
    <div class="scroll"><table><thead><tr><th>№</th><th>Цель</th><th>Свет</th><th>Сверху, °</th><th>Кисть, °</th><th>Команд</th><th>Клеток</th><th>Итог</th></tr></thead>
    <tbody>{"".join(parts)}</tbody></table></div>
    <small>Три компоненты локального вектора вращения камеры. Общий множитель света указан до изменения соотношения цветовых каналов. Положение объективов и фокусное расстояние сохранены.</small>
    <details><summary>Посмотреть десять стартовых кадров</summary><div class="grid">{"".join(frames)}</div></details>
    <p>Все четыре кубика должны лежать на опоре с верной гранью, ошибкой центра до 2 мм, поворота до 5° и наклона до 3°. Нужны отвод руки, самостоятельный STOP и устойчивый результат через 30 тактов. Лимит 5000 команд.</p></section>
    <section><h2>От кадра до шести команд</h2>
    <p>Эпизод {ep:02}, такт 270. «{ESC(event["command"])}» Мозг выдал <code>{ESC(event["event"])}</code> и цель <code>{event["goal"]}</code>. По порядку указаны кубик, грань, целевой поворот и клетка.</p>
    <div class="grid"><figure>{top}<figcaption>Вход мозга</figcaption></figure><figure>{wrist}<figcaption>Вход ACT</figcaption></figure></div>
    <pre>Суставы    {numbers(event["q"])}
ACT        {numbers(event["network"])}
Приводы    {numbers(event["sent"])}</pre>
    <p>В радианах. Основание, плечо, локоть, наклон, вращение кисти, захват. Сеть выбирает команду каждый такт. Код ограничивает выход пределами приводов. При повторном расчёте с подменой только кадра кисти на первый максимальное изменение команды составило {event["max_difference_rad"]:.6f} рад. В симуляцию подмена не отправлялась.</p>
    <details><summary>Вызовы проекта и слоёв на такте 270</summary><pre>{calls}</pre></details>
    <p>Повторена физика {trace["commands"]} команд. Отдельно воспроизведены кадры и выходы обеих сетей за первые {trace["predictions"]} тактов эпизода {ep:02}.</p></section>
    <section><h2>Границы проверки</h2>
    <p>Входные слои Brain и ACT дообучены на симуляции. Прежние параметры N55 сохранены. Свет от 75 до 120% исходного, азимут до ±30°, изменение оттенка. Поперечные компоненты вращения камер до ±1,5° сверху и ±2,5° на кисти, вокруг оптической оси до ±3°. Установка постоянна в пределах одной сборки.</p>
    <p>Использованы шесть заданных команд и одна исходная поза. Реальные тени, блики, искажения объектива, перенос основания, задержки приводов и изменение света на ходу здесь не измерялись. Десять опытов не дают надёжной оценки вероятности успеха на реальном столе.</p>
    <a href="https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/neural-light-view">Код, условия экспериментов и журналы</a></section></main>
    <script>{SCRIPT}</script></html>"""
    output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "verification", "output"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
