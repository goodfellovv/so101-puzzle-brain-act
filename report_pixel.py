"""Summarize every scheduled trial and preserve all command logs in one archive."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np


def read(folder):
    report = json.loads((folder / "results.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    if (
        plan["distribution"] != "pixel-v1"
        or not report["complete"]
        or len(report["trials"]) != 10
    ):
        raise ValueError("A complete pixel-v1 run is required")
    total = commands = images = network = 0
    table = [
        "| Эпизод | Команда | Клетки | Такты | Повторы | Пропуски | STOP | Успех |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for i, r in enumerate(report["trials"]):
        if r["index"] != i:
            raise ValueError("Invalid trial order")
        with np.load(folder / f"{i:02}.npz") as log:
            if len(log["sha256"]) != r["steps"] or log["action"].shape != (
                r["steps"],
                6,
            ):
                raise ValueError("Invalid trace")
        events = [e[1] for e in r["decisions"]]
        cells = sum(c["success"] for c in r["cells"])
        commands += r["steps"]
        images += r["audit"]["camera"]
        network += r["audit"]["network"]
        total += cells
        row = [
            f"{i:02}",
            r["command"],
            f"{cells}/4",
            r["steps"],
            events.count("retry"),
            events.count("skip"),
            "да" if r["stopped"] else "нет",
            "да" if r["success"] else "нет",
        ]
        table.append("| " + " | ".join(map(str, row)) + " |")
    if network != commands or report["successes"] != sum(
        r["success"] for r in report["trials"]
    ):
        raise ValueError("Counts disagree")
    summary = [
        f"**{report['successes']}/10 полных сборок**, {total}/40 правильных клеток. Seed `{plan['seed']}`.",
        f"Число вызовов ACT и число записей в приводы совпали, {network} из {commands}. Получено {images} кадров кисти. Последний кадр при STOP не приводит к записи команды.",
        "\n".join(table),
        "[План](plan.json) · [Результаты по клеткам и решения мозга](results.json)",
    ]
    return "\n\n".join(summary) + "\n"


def export(folder, destination, archive):
    summary = read(folder)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "README.md").write_text(summary)
    for name in ["plan.json", "results.json"]:
        shutil.copyfile(folder / name, destination / name)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name in ["plan.json", "results.json", *[f"{i:02}.npz" for i in range(10)]]:
            out.write(folder / name, name)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("archive", type=Path)
    export(**vars(p.parse_args()))
