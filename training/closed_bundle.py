"""Bundle only an independently audited attempt and its records."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def numbers(arr):
    return "[" + ", ".join(f"{v:+.7f}" for v in arr) + "]"


def export(key, run, protocol, output, checkpoint):
    d = protocol
    f = run
    out = output
    stem = "SO101-" + key.upper()
    a = json.loads((d / "verification.json").read_text())
    r = json.loads((d / "results.json").read_text())
    p = json.loads((d / "plan.json").read_text())
    assert "violations" not in a, "Strict verification report required"
    assert a["episode"] == 0 and a["predictions"] == 341
    assert p["ticks"] == 5000 and p["distribution"] == "floating-v1"
    assert len(p["weights"]) == 1
    src = (d / "versions.txt").read_text().splitlines()[0]
    for k in ["plan", "results"]:
        assert sha(f / (k + ".json")) == sha(d / (k + ".json"))
    assert p["seed"] == a["seed"] and a["successes"] == r["successes"]
    assert a["episodes"] == len(r["trials"]) == 10 and a["commands"] == sum(
        t["steps"] for t in r["trials"]
    )
    assert r["complete"] and len(set(p["fruits"])) == 6 and p["acceptance"]
    total = sum(t["audit"]["cameras"] for t in r["trials"])
    capped = 0
    counts = np.zeros(6, dtype=np.int64)
    maximum = 0.0
    for index, t in enumerate(r["trials"]):
        assert index == t["index"] and t == json.loads(
            (f / f"{index:02}.json").read_text()
        )
        with np.load(f / f"{index:02}.npz") as log:
            if index == 0:
                options = log["latent"][:, 0]
                assert options[53] == 0 and options[54] == 1
            sent = log["action"]
            raw = log["raw"][: len(sent)]
            assert raw.shape == sent.shape == (t["steps"], 6)
            difference = np.abs(sent - raw)
            counts += np.count_nonzero(difference, axis=0)
            capped += t["clipped_ticks"]
            assert np.count_nonzero(difference.any(axis=1)) == t["clipped_ticks"]
            maximum = max(maximum, float(difference.max(initial=0)))

        n = t["steps"] + int(t["stopped"])
        assert t["audit"] == {"cameras": n, "brain": n, "act": n, "written": t["steps"]}
    wins = a["successes"]
    trials = r["trials"]
    positions = sum(c["success"] for t in trials for c in t["cells"])

    def fmt(t):
        correct = sum(c["success"] for c in t["cells"])
        site = ", ".join(f"{z * 1000:+.1f}" for z in t["site"])
        return f"| {t['index']:02} | {t['command']} | {site} | {t['steps']} | {correct} | {'да' if t['stopped'] else 'нет'} | {'да' if t['success'] else 'нет'} |"

    rows = "\n".join(fmt(t) for t in trials)
    sample = next(e for e in a["examples"] if e["tick"] == 54)
    after = max(a["wrist_54_follow_up"], key=lambda x: x[1])
    ssite = [round(1000 * v, 3) for v in sample["site"]]
    table = "\n".join(sample["calls"])
    weights, expected = next(iter(p["weights"].items()))
    wp = checkpoint
    assert wp.name == weights and len(src) == 40
    assert sha(wp) == expected
    print(
        key,
        "score",
        wins,
        "/10",
        positions,
        "/40",
        a["commands"],
        "cmds",
        total,
        "observations",
        "changed",
        sample["max_difference_rad"],
        after,
    )
    link = "https://github.com/goodfellovv/so101-puzzle-brain-act/tree/" + src
    replay = link.replace("/tree/", "/blob/") + "/verify_neural.py"
    done = sorted({k for k, t in zip(p["fruits"], trials, strict=True) if t["success"]})
    light = [x["brightness"] for x in p["conditions"]]
    rotations = np.abs(np.array([x["tilt"] for x in p["conditions"]])).max(axis=0)
    text = f"""# SO-101 · {key.upper()} · {wins} из 10 в MuJoCo

После 30 тактов покоя в допуске {positions} из 40 деталей. Порог проекта 8/10 {"пройден" if wins >= 8 else "не пройден"}. В каждом эпизоде одна неизменная команда. Стол без разметки. Мозг указывает место сборки на первом кадре, оно фиксируется в журнале. Испытана одна случайная серия с этими весами. Выборка из десяти сцен не гарантирует такую частоту успеха на следующих десяти или на реальном столе.

[Версия кода]({link}) · [план](plan.json) · [все оценки](results.json) · [проверка и вызовы](verification.json) · [контрольные суммы](versions.txt)

* Seed `{p["seed"]}`
* Веса `{weights}`, SHA-256 `{expected}`
* Всего {total} пар RGB-наблюдений и столько же вызовов каждой сети. В приводы отправлено {a["commands"]} команд. В момент STOP обе сети опрашиваются, новая команда приводам не отправляется.

| № | Запрос | Центр от сети, мм | Команды | В допуске из 4 | STOP | Зачёт |
|---|---|---|---:|---:|---|---|
{rows}

Зачёт требует правильных деталей, граней и положения, отклонения центра до 2 мм, поворота до 5°, наклона до 3°, опоры, отвода руки и сигнала STOP. Лимит 5000 команд. Выполнен [повтор физики]({replay}) всех десяти эпизодов с проверкой положений после каждого шага. Отдельно заново вычислены оба изображения, решения и командные выходы первых {a["predictions"]} тактов эпизода 00.

Полные сборки получились для {len(done)} из 6 фруктов. Центры успешных сборок с округлением до миллиметра занимают {r["unique_sites_mm"]} разных позиций. В серии яркость источников составляла {100 * min(light):.1f}–{100 * max(light):.1f}% от базовой. Максимальные по модулю повороты вокруг локальных осей камер в градусах — сверху {rotations[0].round(2).tolist()}, на кисти {rotations[1].round(2).tolist()}. Положение креплений в этой приёмке сохранялось.

## Один такт из журнала

Эпизод 00, такт 54. «{sample["command"]}» Решение мозга `{sample["event"]}`, цель `{sample["goal"]}` в порядке «кубик, грань, целевой поворот, клетка». Индексы с нуля. Центр `{ssite}` мм. Углы указаны в радианах с округлением, в JSON сохранена полная точность.

~~~text
Датчики  {numbers(sample["q"])}
ACT      {numbers(sample["network"])}
Приводы  {numbers(sample["sent"])}
~~~

1. `neural_trial.control_tick` вызывает `observe` и `Sim.frames`. Два RGB 320 × 240 и шесть углов преобразуются в тензоры.
2. `ClosedController.forward` вызывает `AssemblyBrain.forward`. Верхние кадры и текст определяют событие, цель и обновление памяти. Мозг не получает углов или телеметрии кубиков.
3. `SensorACT.forward` принимает RGB кисти, углы и цель. Внутри модели работают зрительные слои и рекуррентное внимание к двигательным запросам. Сеть выбирает моменты сохранения обзоров и чтения их в полном разрешении. На этом такте срабатывает чтение в полном разрешении. `ChunkReadout.forward` передаёт свидетельства с текущего кадра, выход внимания и углы в финальный слой `joints`. Нейросеть выдаёт сразу шесть абсолютных углов.
4. `numpy.clip` ограничивает выход по границам приводов. `Sim.step`, `Sim.advance` и MuJoCo применяют команду. `run_trial` сверяет входы и записывает их хеши, цели и выходы. Оценка по состоянию кубиков доступна только проверяющей стороне.

Во всей серии ограничение диапазона изменило хотя бы один выход на {capped} из {a["commands"]} отправленных тактов. Число ограничений в порядке приводов `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` равно `{counts.tolist()}`. Учтены даже изменения на уровне машинной точности. Максимальная величина ограничения одного выхода составила {maximum:.8g} рад. Дополнительной поправки к углам нет.

В отдельном расчёте заменили только кистевой кадр 54 на начальный. Верхний кадр, углы, память до вмешательства и команда совпадали. Сразу максимальная разница составила {sample["max_difference_rad"]:.6f} рад, на дальнейших 30 тактах с одинаковыми наблюдениями достигла {after[1]:.5f} рад на такте {after[0]}. Второй выход в симулятор не передавался.

<details>
<summary>Вызовы проекта и нейронных слоёв на такте 54 по порядку</summary>

~~~text
{table}
~~~

</details>

## Границы проверки

В floating-v1 произвольны повороты и верхние грани на старте, позиции случайны в зоне генератора pixel_layout внутри радиусов 96–280 мм от оси руки. Ракурсы камер, яркость, оттенок и направление света меняются от сцены к сцене. Смещения креплений входят в обучение и отдельную отладку. Внутри одной сцены свет и крепления постоянны. Выбор новой цели зависит в том числе от распознавания возврата руки. Длительная блокировка может остаться незамеченной. Изменения основания, произвольные начальные углы руки и перенос на физическую SO-101 в этом счёте не проверены.

Поддерживаются шесть команд. Целевой поворот во всех образцах нулевой, поле поворота отдельно не влияет на движение. Зрительные признаки и двигательные демонстрации частично перенесены из F47. Типы движений заданы архитектурой. Их выбор, продолжение, переключение и выход в суставы выполняются моделью. В коде управления нет внешнего поиска центра или контура, геометрического решения суставных углов, таймера фаз и доступа к демонстрациям.
"""
    (d / "REPORT.md").write_text(text)
    pack = out / (stem + ".zip")
    with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(10):
            for suf in ("json", "npz"):
                path = f / f"{i:02}.{suf}"
                z.write(path, path.name)
        for k in [
            "plan.json",
            "results.json",
            "verification.json",
            "versions.txt",
            "REPORT.md",
        ]:
            z.write(d / k, k)
    files = [pack, *[out / (stem + "." + k) for k in ("html", "mp4", "png")], wp]
    (out / (stem + "-SHA256SUMS.txt")).write_text(
        "".join(f"{sha(t)}  {t.name}\n" for t in files)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", help="Trial name such as C46")
    for arg in ("run", "protocol", "output", "checkpoint"):
        parser.add_argument(arg, type=Path)
    export(**vars(parser.parse_args()))
