"""Re-render all demonstration runs or a complete evaluation from recorded states."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from library_scene import LibrarySim, configure_foreign
from training.closed_mount import RandomMount
from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font, read
from trio_scene import TrioSim


def foreign_frames(sim, rig, rows, traces, stride, cache):
    """Render one episode at a time to avoid uploading 24 textures for every frame."""
    original = sim.model.tex_data.copy()
    offsets = {}
    for i, (row, (q, _)) in enumerate(zip(rows, traces, strict=True)):
        sim.model.tex_data[:] = original
        meta = configure_foreign(sim, row["seed"], i, row["label"])
        if meta != row["foreign_art"]:
            raise ValueError("Unexpected texture assignment")
        sim.bind([card["identity"] for card in row["cards"]])
        for j in [*range(0, len(q) - 1, stride), len(q) - 1]:
            sim.data.qpos[:] = q[j]
            rig.vary(row["seed"], i, shifted=True)
            rgb = sim.frames(["top"])["top"]
            offsets[i, j] = cache.tell()
            cache.write(rgb.tobytes())
    return offsets


def variety_frames(plan, rows, traces, stride, cache):
    """Render one registered box at a time, checking all sampled RGB below."""
    from library_series import kit_at
    from reference_scene import ReferenceSim, sources

    offsets = {}
    for i, (row, (q, _)) in enumerate(zip(rows, traces, strict=True)):
        box = kit_at(plan, i)
        if (
            row["sources"] != sources(*box)
            or not row["public_scene"]
            or row["seed"] != int(plan["seed"])
            or row["index"] != i
            or row["weights"] != rows[0]["weights"]
        ):
            raise ValueError(f"Different source, order or checkpoint in {i}")
        sim = ReferenceSim(*box, public=True)
        try:
            rig = RandomMount(sim)
            sim.bind([card["identity"] for card in row["cards"]])
            for j in [*range(0, len(q) - 1, stride), len(q) - 1]:
                sim.data.qpos[:] = q[j]
                rig.vary(row["seed"], i, shifted=True)
                offsets[i, j] = cache.tell()
                cache.write(sim.frames(["top"])["top"].tobytes())
        finally:
            sim.close()
            del rig, sim
    return offsets


def video(files, output, pilots=False, stride=9, recovery=False, kit=None):
    with TemporaryFile() as cache:
        _render(files, output, pilots, stride, recovery, cache, kit)


def _render(files, output, pilots, stride, recovery, cache, kit):
    rows = [json.loads(p.read_text()) for p in files]
    novel = "foreign_art" in rows[0]
    plan_file = files[0].parent / "plan.json"
    plan = (
        json.loads(plan_file.read_text()) if plan_file.exists() and not pilots else {}
    )
    variety = plan.get("distribution") == "unseen-variety-v1"
    if variety and (kit or len(rows) != 10):
        raise ValueError("Provide the complete series without an artwork override")
    registered = pilots and rows[0].get("collections") == 3
    traces = [read(p.with_suffix(".npz")) for p in files]
    last = max(len(q) - 1 for q, _ in traces)
    size = (1560, 892) if pilots else (1728, 808)
    bg = Image.new("RGB", size, PAPER)
    p = ImageDraw.Draw(bg)
    p.rectangle((0, 0, size[0], 92), fill=TEXT)
    title = "SO-101    /    Сборка рисунка на столе"
    if rows[0].get("collections") == 3:
        title = "SO-101    /    Фрукты, сказки и собаки"
    if (
        not pilots
        and rows[0].get("collections") == 3
        and not any(6 <= r["label"] < 12 for r in rows)
    ):
        title = "SO-101    /    K62    /    Шесть фруктов и четыре собаки"
    if registered:
        title = "SO-101    /    K56    /    Подключение собак по рисункам"
    if kit:
        title = "SO-101    /    Сборка новых рисунков по карточке"
        if all(r["label"] < 6 for r in rows):
            title = "SO-101    /    Шесть фруктов с теми же весами"
    if recovery:
        title = "SO-101    /    K22    /    Повторная сборка после смещения детали"
    if novel:
        title = "SO-101    /    K30    /    Незнакомые рисунки на посторонних кубиках"
    if variety:
        title = "SO-101    /    Один контроллер, десять разных наборов кубиков"
    p.text((25, 12), title, font=font(31, True), fill="white")
    sub = (
        "Опыты с двумя камерами    •    слева вид сверху, справа вид с кисти"
        if pilots
        else "10 новых раскладок    •    Разные грани, повороты, свет и положение камер"
    )
    p.text(
        (26, 57),
        f"{sub}    •    MuJoCo    •    {stride * 20 / 30:g}×",
        font=font(20),
        fill="#9BE2D3",
    )
    foot = (
        "Внизу одну деталь вернули на стол на такте 940. Слева она перекрыла следующую клетку, справа оказалась на свободном месте."
        if pilots
        else f"Seed {rows[0]['seed']}     •     Успех требует правильной остановки и точности каждой доступной детали до 2 мм и 5°."
    )
    if registered:
        foot = f"Seed {rows[0]['seed']}    •    Четыре отладочных опыта. Зелёный цвет означает выполнение всей доступной части задачи."
    if recovery:
        foot = "На такте 940 в двух нижних сценах первую деталь вернули на стол. Обе сети узнают об этом только из новых кадров."
    p.text((25, size[1] - 38), foot, font=font(18), fill=TEXT)
    head, small = font(20 if pilots else 16, True), font(17 if pilots else 15)
    compact = font(14, True)
    if variety:
        offsets = variety_frames(plan, rows, traces, stride, cache)
        sim = None
    elif kit:
        from reference_scene import ReferenceSim, sources

        source = sources(*kit)
        if any(
            r.get("sources") != source
            or r.get("public_scene") != rows[0].get("public_scene")
            for r in rows
        ):
            raise ValueError("Registered art mismatch")
        sim = ReferenceSim(*kit, public=rows[0].get("public_scene", False))
    elif "sources" in rows[0]:
        raise ValueError("Pass --kit ZIP JSON for the captured artwork")
    else:
        sim = TrioSim() if rows[0].get("collections") == 3 else LibrarySim()
    rig = RandomMount(sim) if sim is not None else None
    process = encode(output, *size)
    checked = 0
    try:
        if novel:
            offsets = foreign_frames(sim, rig, rows, traces, stride, cache)
        for tick in [*range(0, last, stride), last]:
            for i, (row, (q, hashes), src) in enumerate(
                zip(rows, traces, files, strict=True)
            ):
                j = min(len(q) - 1, tick)
                done = j == len(q) - 1
                if done and tick - stride >= j:
                    continue
                w, h = (376, 282) if pilots else (320, 240)
                x = 20 + (i % 2) * 768 if pilots else 24 + (i % 5) * 340
                y = 110 + (i // 2) * 372 if pilots else 112 + (i // 5) * 322
                names = ["top", "wrist"] if pilots else ["top"]
                if novel or variety:
                    cache.seek(offsets[i, j])
                    buffer = cache.read(240 * 320 * 3)
                    views = [np.frombuffer(buffer, dtype=np.uint8).reshape(240, 320, 3)]
                else:
                    sim.bind([card["identity"] for card in row["cards"]])
                    sim.data.qpos[:] = q[j]
                    rig.vary(row["seed"], row["index"], shifted=True)
                    views = sim.frames(names).values()
                for c, view in enumerate(views):
                    if j < len(hashes):
                        if digest(view) != hashes[j, c]:
                            raise ValueError(f"Replay mismatch at {i=} {j=} {c=}")
                        checked += 1
                    bg.paste(
                        Image.fromarray(view).resize((w, h)), (x + c * (w + 2), y + 39)
                    )
                width = w * len(names) + len(names) - 1
                color = (TEAL if row["success"] else RED) if done else TEXT
                p.rectangle((x, y, x + width - 1, y + 38), fill=color)
                p.rectangle((x, y + 39 + h, x + width - 1, y + 69 + h), fill=PAPER)
                mode = src.parent.name.upper()
                if registered:
                    mode = f"Подходят {len(row['available'])} из 4"
                if "external" in row:
                    mode = (
                        "Сдвиг в сторону"
                        if row["external"].get("separate")
                        else "Перекрытие поля"
                    )
                if recovery:
                    mode = (
                        "Без вмешательства",
                        "Полный комплект",
                        "На исходное место",
                        "На другое место",
                    )[i]
                header = (mode + "   ·   " if pilots else f"{i + 1:02}   ") + row[
                    "command"
                ]
                status = f"Такт {min(row['steps'], j)}"
                if done:
                    n = len(row["available"])
                    status = f"{len(row['placed'])}/{n}" if n else "СТОП"
                # Preserve the gutter between long Russian requests and the timer.
                length = head.getlength(header) + head.getlength("Такт 5000")
                label = compact if length > width - 30 else head
                p.text((x + 10, y + 19), header, font=label, anchor="lm", fill="white")
                p.text(
                    (x + width - 10, y + 19),
                    status,
                    font=label,
                    anchor="rm",
                    fill="white",
                )
                line = f"Сеть нашла {row['number']} из 4"
                if done:
                    line += "    ·    " + ("СТОП" if row["stopped"] else "Лимит")
                if "external" in row and j >= row["external"]["at"]:
                    repeated = row["external"]["requested_again"]
                    line += "    ·    " + (
                        "Сеть заново запросила деталь"
                        if repeated and j >= repeated[0]
                        else "Установленная деталь убрана"
                    )
                p.text((x + 2, y + 43 + h), line, font=small, fill=color)
            process.stdin.write(bg.tobytes())
        for _ in range(60):
            process.stdin.write(bg.tobytes())
    finally:
        if sim is not None:
            sim.close()
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoder failed")
    print(output, "matched source frame hashes", checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--kit", nargs=2, type=Path, metavar=("ZIP", "JSON"))
    parser.add_argument("--sticker-map", type=Path)
    option = parser.add_mutually_exclusive_group()
    option.add_argument("--series", type=Path)
    option.add_argument("--reference", type=Path, help="Four K57 diagnostics")
    option.add_argument(
        "--recovery", type=Path, help="K24 series folder for a full kit comparison"
    )
    args = parser.parse_args()
    if args.sticker_map:
        if not args.kit:
            parser.error("--sticker-map needs --kit")
        args.kit.append(args.sticker_map)
    if args.series:
        files = [args.series / f"{i:02}.json" for i in range(10)]
    elif args.reference:
        files = [args.reference / f"{i:02}.json" for i in range(4)]
    elif args.recovery:
        root = Path("outputs/library")
        files = [
            root / "k22/00.json",
            args.recovery / "00.json",
            root / "k26/00.json",
            root / "k26b/00.json",
        ]
    else:
        files = [
            Path("outputs/library") / f"{key}.json"
            for key in ("k10/00", "k07/02", "k12/01", "k12b/01")
        ]
    video(
        files, args.output, not args.series, recovery=bool(args.recovery), kit=args.kit
    )
