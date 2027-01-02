"""Reproduce the overhead return detector and corrective ACT from training data."""

import argparse
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from training.unseen_extension_data import D, M, digest, manifest

INPUTS = "unseen-correction.sha256"
OUTPUTS = "unseen-correction-models.sha256"


def paths(guard=False):
    data = [
        Path("data/closed/attention.npy"),
        Path("data/closed/pairs.npy"),
        D / "u218.npy",
        D / "u249.npy",
        D / "u247-window.pt",
        D / "u251-fit.npz",
        D / "u251-dev.npz",
        *(D / f"u245-train-{c}.npz" for c in range(4)),
        *(
            D / f"u247-{group}-{i:02}.pt"
            for group, count in (("train", 16), ("dev", 8))
            for i in range(count)
        ),
    ]
    outputs = [
        D / "u245-output.npz",
        D / "u249-output.npz",
        M / "u237.pt",
        M / "u247.pt",
        M / "u253.pt",
    ]
    if guard:
        data.extend(
            D / f"u260-{group}-{i:02}.pt"
            for group, count in (("train", 12), ("dev", 4))
            for i in range(count)
        )
        outputs.extend([M / "u264.pt", M / "u272-package.pt"])
    return data, [M / "u205-package.pt"], outputs


def pack(dest, guard=False):
    data, base, targets = paths(guard)
    guide = f"""# Обучение модулей коррекции

Распакуйте архив в чистую копию репозитория, установите зависимости
requirements-neural.txt и скачайте checkpoints/unseen/u205-package.pt.
Воспроизведение на CPU из корня проекта выполняется следующими командами.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check {INPUTS}
python -m training.unseen_corrective_data --reproduce
sha256sum --check {OUTPUTS}
```

pairs.npy и u218.npy содержат фрагменты верхней камеры при возвращении
руки и в движении. В attention.npy лежат учебные отсчёты и команды.
В u245-train-* находятся демонстрации для обучения ACT. В u249.npy
сохранены награды за все четыре варианта на 40 учебных состояниях.
Они позволяют воспроизвести выбор проекции без нового физического опыта.
u247-window.pt содержит параметры начальной сетки внимания, остальные
файлы u247 — признаки изображений на входе обучаемых слоёв и метки.
u251-fit и u251-dev содержат последовательности обратной связи.
Исходные изображения кисти генерируются отдельно в training.unseen_visual_correction.
Проверочные сборки в обучающие данные не включены.
"""
    if guard:
        guide += """
В файлах u260 находятся выходы внимания по снимкам кисти и учебная
метка присутствия. В программе воспроизведения они используются для
повторного обучения U264 и создания u272-package.pt. Модель U237
проверяется отдельно и в пакет управления U272 не включена.
"""
    assert not dest.exists()
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for path in data:
            z.write(path)
        z.writestr("unseen-correction.md", guide)
        z.writestr(INPUTS, manifest(data + base))
        z.writestr(OUTPUTS, manifest(targets))
    with ZipFile(tmp) as z:
        assert not z.testzip() and len(z.namelist()) == len(data) + 3
    tmp.rename(dest)
    print("verified", len(data), dest, dest.stat().st_size, digest(dest))


def rebuild_projection():
    import numpy as np

    from training.unseen_safe_projection import MODEL, projection
    from training.unseen_short_decoder import WEIGHTS, hidden, solve

    rng = np.random.default_rng(550683)
    w = rng.normal(0, 0.63, (2, 96))
    b = rng.normal(0, 0.75, 96)
    heads = []
    for c in range(4):
        with np.load(D / f"u245-train-{c}.npz") as f:
            x, y = f["x"], f["y"]
        if not c:
            w = (w / x.std(0)[:, None]).astype(np.float32)
            b = (b - x.mean(0) @ w).astype(np.float32)
        heads.append(solve(hidden(x.astype(np.float32), w, b), y))
    heads = np.stack(heads)
    np.savez(WEIGHTS, w=w, b=b, heads=heads)
    ratings = []
    for v in np.load(D / "u249.npy"):
        won, hit, early = v[:, 2:5].sum(0).astype(int).tolist()
        tail = np.quantile(np.linalg.norm(v[:, 6:8], axis=1), 0.95)
        ratings.append((int(early), int(hit), -int(won), tail))
    assert len(ratings) == 4
    idx = min(range(4), key=ratings.__getitem__)
    choice = (0, 0.35, 0.65, 0.95)[idx]
    print("selected", choice, flush=True)
    np.savez(MODEL, w=w, b=b, heads=projection(w, b, heads, choice))


def reproduce():
    guard = "u272-package.pt" in Path(OUTPUTS).read_text()
    data, base, targets = paths(guard)
    assert manifest(data + base) == Path(INPUTS).read_text()
    assert not any(p.exists() for p in targets)
    stages = [
        ("training.unseen_corrective_data", "--projection"),
        ("training.unseen_visual_return",),
        ("training.unseen_visual_correction", "train"),
        ("training.unseen_recurrent_query", "--two-scale"),
    ]
    if guard:
        stages.extend(
            [
                ("training.unseen_invariant_presence",),
                ("training.unseen_guard_package", "--rebuild"),
            ]
        )
    for cmd in stages:
        subprocess.run([sys.executable, "-um", *cmd], check=True)
    assert manifest(targets) == Path(OUTPUTS).read_text()
    print("identical", len(targets), "passed True")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pack", type=Path)
    g.add_argument("--reproduce", action="store_true")
    g.add_argument("--projection", action="store_true")
    p.add_argument(
        "--guard",
        action="store_true",
        help="Include occupancy training and U272 when packing",
    )
    options = p.parse_args()
    if options.reproduce:
        reproduce()
    elif options.projection:
        assert not any(p.exists() for p in paths()[2][:2])
        rebuild_projection()
    else:
        pack(options.pack, options.guard)
