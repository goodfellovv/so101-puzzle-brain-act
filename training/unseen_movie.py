"""Re-render the two recorded carrot trials and require matching source frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evaluate import checksum
from reference_scene import ReferenceSim
from training.closed_mount import RandomMount
from training.closed_video import PAPER, RED, TEAL, TEXT, digest, encode, font, read
from training.vegetables import ARCHIVE, MANIFEST


def render(folder, output, variant="u17"):
    paths = [folder / v / "00.npz" for v in ("u14", variant)]
    trial = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    verified = json.loads((folder / variant / "verified.json").read_text())
    shift = json.loads((folder / variant / "intervention.json").read_text())
    assert all(
        checksum(p) == r["trace_sha256"] for p, r in zip(paths, trial, strict=True)
    )
    assert (
        trial[0]["weights"] == shift["weights"]
        and trial[1]["weights"] == shift.get("candidate", shift["weights"])
        and trial[0]["site"] == trial[1]["site"]
        and trial[0]["trace_sha256"] == shift["control"]
        and verified["matched_prefix"] == shift["at"]
    )
    records = [read(p) for p in paths]
    assert np.array_equal(records[0][1][: shift["at"]], records[1][1][: shift["at"]])
    at = shift["at"]
    chosen = verified["selected_again"]
    end = max(len(t[0]) - 1 for t in records)
    canvas = Image.new("RGB", (1376, 806), PAPER)
    pen = ImageDraw.Draw(canvas)
    pen.rectangle((0, 0, 1376, 98), fill=TEXT)
    pen.text(
        (32, 12), "SO-101    /    «Собери морковь»", font=font(33, True), fill="white"
    )
    pen.text(
        (34, 61),
        "Одинаковые веса U14 и начальная сцена    ·    MuJoCo    ·    Вид сверху"
        if variant == "u17"
        else "Слева U14, справа U41 с новой GRU    ·    Одинаковая сцена до вмешательства    ·    MuJoCo",
        font=font(19),
        fill="#8FE3C4",
    )
    title = font(22, True)
    label = font(19)
    sim = ReferenceSim(ARCHIVE, MANIFEST, public=True)
    rig = RandomMount(sim)
    process = encode(output, *canvas.size)
    checked = 0
    try:
        sim.bind([card["identity"] for card in trial[0]["cards"]])
        ticks = sorted({*range(0, end, 9), at - 1, at, *chosen, end})
        for i in ticks:
            for k, ((positions, hashes), r) in enumerate(
                zip(records, trial, strict=True)
            ):
                j = min(i, len(positions) - 1)
                x = 32 + 672 * k
                if j == i:
                    sim.data.qpos[:] = positions[j]
                    rig.vary(r["seed"], r["index"], shifted=True)
                    frame = sim.frames(["top"])["top"]
                    if j < len(hashes):
                        if digest(frame) != hashes[j, 0]:
                            raise ValueError(f"source mismatch {i} {k}")
                        checked += 1
                    canvas.paste(Image.fromarray(frame).resize((640, 480)), (x, 170))
                finished = i >= r["steps"]
                col = (TEAL if r["success"] else RED) if finished else TEXT
                head = ["Без вмешательства", "С возвратом кубика на стол"][k]
                pen.rectangle((x, 119, x + 639, 169), fill=col)
                pen.text((x + 15, 144), head, font=title, fill="white", anchor="lm")
                pen.text(
                    (x + 622, 144),
                    f"Такт {min(j, r['steps'])}",
                    font=label,
                    fill="white",
                    anchor="rm",
                )
                pen.rectangle((x, 650, x + 639, 704), fill=PAPER)
                if finished:
                    line = f"Поставлено {len(r['placed'])}/4    ·    " + (
                        "СТОП" if r["stopped"] else "Лимит"
                    )
                elif k and chosen and i >= chosen[0]:
                    line = "Сеть снова выбрала возвращённую деталь"
                elif k and i >= at:
                    line = "Первая деталь снова на исходном месте"
                else:
                    line = "Сеть управляет рукой"
                pen.text((x + 1, 661), line, font=title, fill=col)
            pen.rectangle((32, 711, 1343, 717), fill="#C7D3CF")
            pen.rectangle((32, 711, 32 + int(1311 * i / end), 717), fill=TEAL)
            pen.rectangle((30, 724, 1360, 805), fill=PAPER)
            line = f"На такте {at} в правой сцене один кубик перемещён на {shift['distance_mm']:.1f} мм. Сеть не получила сигнала о вмешательстве."
            pen.text((32, 736), line, font=label, fill=TEXT)
            pen.text(
                (32, 766),
                f"Seed {trial[0]['seed']}    ·    Одна команда    ·    Ускорение 6× с паузами на ключевых кадрах",
                font=label,
                fill=TEXT,
            )
            n = 52 if i == end else 24 if i in (at - 1, at, *chosen) else 1
            buffer = canvas.tobytes()
            for _ in range(n):
                process.stdin.write(buffer)
    finally:
        sim.close()
        process.stdin.close()
        if process.wait():
            raise RuntimeError("video encoder failed")
    print(output, checked, "source views verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", choices=("u17", "u41"), default="u17")
    args = p.parse_args()
    render(args.folder, args.output, args.variant)
