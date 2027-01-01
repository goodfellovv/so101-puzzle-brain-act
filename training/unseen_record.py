"""Generate a human-readable control tick and complete call trace from verified logs."""

import argparse
import json
from pathlib import Path


def numbers(values):
    return "[" + ", ".join(f"{n:.8f}" for n in values) + "]"


def record(folder, tick):
    details = json.loads((folder / "control.json").read_text())
    row = next(r for r in details["examples"] if r["tick"] == tick)
    if not row.get("calls"):
        raise ValueError("The audit stores call traces at ticks 54 and 270")
    verification = json.loads((folder / "verified.json").read_text())
    results = json.loads((folder / "results.json").read_text())
    if not (
        verification["replayed"] == 10
        and verification["successes"] == results["successes"]
    ):
        raise ValueError("Incomplete physics verification")
    ep = details["episode"]
    part, face, rotation, cell = row["goal"]
    count = len(row["calls"])
    calls = "\n".join(f"{i:03d}  {v}" for i, v in enumerate(row["calls"], 1))
    commands = verification["commands"]
    return f"""# Один такт из серии {folder.name.upper()}

Серия с seed `{verification["seed"]}`, опыт {ep}, такт {tick}. Индексы от нуля. В журнале [control.json](control.json) сохранены исходные числа без округления и хеши кадров. Пары предсказаний на первых {details["predictions"]} тактах перепроверены двумя сетями. Отдельно воспроизведены в MuJoCo все {commands} команд серии. Итог по [повторной проверке](verified.json) равен {verification["successes"]}/10.

## Данные

Команда «{row["command"]}» сохраняется до окончания опыта. Обе камеры дают RGB размером 320 × 240. Для этого такта получены следующие значения.

```text
SHA-256 top    {row["top_sha256"]}
SHA-256 wrist  {row["wrist_sha256"]}
q, рад         {numbers(row["q"])}
```

Мозг получает текст, верхний кадр и собственную память. Решение `{row["event"]}`, часть {part}, грань {face}, поворот {rotation}, клетка {cell}. Место сборки {numbers(row["site"])} м закодировано в цели. ACT видит кадр кисти, углы, цель с кодом набора и собственную память.

```text
ACT, рад        {numbers(row["network"])}
В приводы, рад  {numbers(row["sent"])}
```

Для контроля влияния изображения в отдельном вычислении на том же состоянии заменили кадр кисти первым кадром. Максимальное изменение команды составило {row["max_difference_rad"]:.8f} рад. В саму руку результат подмены не отправлялся. Наличие изображения на входе при каждом вызове не гарантирует чувствительность каждого выхода к мгновенной замене изображения. Результаты замены на других тактах и последействие через память доступны в исходном журнале.

## Последовательность вызовов

{count} записей из трассы функций управления, модулей PyTorch и операций ввода-вывода. Повторы сохранены. Внутренние операции ядер PyTorch и физического движка отдельно не трассировались.

```text
{calls}
```
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--tick", type=int, default=54, choices=[54, 270])
    a = p.parse_args()
    (a.folder / f"tick-{a.tick}.md").write_text(record(a.folder, a.tick))
