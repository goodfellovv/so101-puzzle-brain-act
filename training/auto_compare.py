"""Put both recorded camera pairs on a common time axis. Never runs the controller."""

import subprocess
from pathlib import Path

import numpy as np


def title(x, y, message, size, color="edf5fa", bold=False, enable=None):
    weight = "-Bold" if bold else ""
    face = f"/usr/share/fonts/truetype/dejavu/DejaVuSans{weight}.ttf"
    cmd = f"drawtext=fontfile={face}:text='{message}':x={x}:y={y}:fontsize={size}:fontcolor=0x{color}"
    if enable:
        cmd += f":enable='{enable}'"
    return cmd


def render(folder=Path("outputs/autonomous")):
    args = ["ffmpeg", "-v", "error", "-y", "-filter_complex_threads", "1"]
    clips = ["u17", "u19"]
    logs = [np.load(folder / f"{k}.npy") for k in clips]
    span = max(map(len, logs)) / 60 + 2
    graph = [f"color=0x101b26:s=1260x886:r=20:d={span:.3f}[canvas]"]
    labels = [
        title(26, 22, "Собери клубнику", 32, bold=True),
        title(28, 66, "Первая деталь", 19, "a9c5d5"),
        title(300, 65, "Верхняя камера", 20, "a9c5d5"),
        title(776, 65, "Камера кисти", 20, "a9c5d5"),
        title(905, 29, "SO-101    /    MuJoCo    /    2×", 21, "a9c5d5"),
        title(
            28,
            849,
            "Seed 318583    ·    Одна раскладка    ·    Одинаковые веса ACT    ·    Два варианта выбора первой цели",
            18,
            "a9c5d5",
        ),
    ]
    last = "canvas"
    for j, (k, rows) in enumerate(zip(clips, logs)):
        file = folder / f"SO101-{k.upper()}-attempt.mp4"
        args += ["-i", str(file)]
        y = 100 + 374 * j
        active = (len(rows) - 1) / 60
        graph.append(
            f"[{j}:v]scale=960:360:flags=lanczos,tpad=stop_mode=clone:stop_duration={span:.3f}[cam{j}]"
        )
        graph.append(f"[{last}][cam{j}]overlay=x=284:y={y}:shortest=1[t{j}]")
        last = f"t{j}"
        goal = rows[0, 12:32]
        item = int(goal[:4].argmax())
        cell = int(goal[14:18].argmax())
        center = tuple(np.rint(goal[-2:] * 1000).astype(int))
        color = "79d2fa" if j == 0 else "6ce1bc"
        labels.extend(
            [
                title(28, y + 34, k.upper(), 33, color, bold=True),
                title(
                    28,
                    y + 95,
                    "Свободное место" if j == 0 else "Место и доступ",
                    21,
                    bold=True,
                ),
                title(
                    28, y + 125, "для сборки" if j == 0 else "к кубику", 21, bold=True
                ),
                title(28, y + 188, f"Цель  ·  кубик {item}", 20),
                title(28, y + 219, f"Клетка {cell}", 20),
                title(28, y + 253, f"Центр {center[0]}, {center[1]} мм", 18, "b6c8d4"),
                title(
                    28, y + 305, "В движении", 18, color, enable=f"lt(t,{active:.4f})"
                ),
                title(
                    28,
                    y + 305,
                    "Конец записи",
                    18,
                    color,
                    enable=f"gte(t,{active:.4f})",
                ),
            ]
        )
    graph.append(f"[{last}]" + ",".join(labels) + "[movie]")
    args += [
        "-filter_complex",
        ";".join(graph),
        "-map",
        "[movie]",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "1",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(folder / "SO101-U17-U19.mp4"),
    ]
    subprocess.run(args, check=True)


if __name__ == "__main__":
    render()
