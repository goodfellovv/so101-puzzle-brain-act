"""U206. Rebuild scale pooling and, when selected, the modulated wrist head."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from training.unseen_extension_data import D, M, digest, manifest

CFG = D / "u205.json"
CHECK, RESULT = "unseen-pool.sha256", "unseen-pool-models.sha256"


def paths():
    cfg = json.loads(CFG.read_text())
    assert isinstance(cfg["wrist"], bool) and set(cfg) == {"wrist"}
    data = [CFG, D / "u200.pt", D / "u201.pt"]
    models = [M / x for x in ("u22.pt", "u58-package.pt", "u132.pt", "u191-package.pt")]
    targets = [M / "u200.pt", M / "u205-package.pt"]
    if cfg["wrist"]:
        data += [D / "u80-focus.pt", D / "u85-focus.pt"]
        data += [
            D / f"u35-{split}.pt"
            for split in (
                "dev",
                "trio-dev",
                "neighbors",
                "train",
                "trio-train",
                "procedural",
                "synthetic-train",
            )
        ]
        models.append(M / "u42.pt")
        targets.append(M / "u193.pt")
    return cfg, data, models, targets


def pack(dest):
    cfg, data, models, targets = paths()
    guide = f"""# Данные обновления U205

В чистой копии кода распакуйте ZIP в корень репозитория. Подготовьте
виртуальную среду с requirements-neural.txt и скачайте базовые веса из
раздела моделей. Нужны {", ".join(str(f) for f in models)}.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c {CHECK}
python -m training.unseen_pooled_data --reproduce
sha256sum -c {RESULT}
```

U200 содержит ответы двух вариантов внимания и эталон присутствия частей
для 600 учебных кадров, U201 используется только при проверке. Если выбрана
дополнительная сеть кисти, в архив включены признаки из U35, U80 и U85.
Эти данные воспроизводят обучение новых модулей, для извлечения признаков
с нуля понадобятся прежние модели и исходные изображения.
"""
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for path in data:
            z.write(path)
        z.writestr("unseen-pool.md", guide)
        z.writestr(CHECK, manifest(data + models))
        z.writestr(RESULT, manifest(targets))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for path in data:
            assert z.read(path.as_posix()) == path.read_bytes()
    tmp.replace(dest)
    print(cfg, dest, dest.stat().st_size, digest(dest))


def rebuild():
    import subprocess
    import sys

    cfg, data, models, targets = paths()
    assert manifest(data + models) == Path(CHECK).read_text()
    assert not any(p.exists() for p in targets)
    stages = [("training.unseen_pool", "fit")]
    if cfg["wrist"]:
        stages.append(("training.unseen_modulation",))
    stages.append(("training.unseen_pooled_install", "--rebuild"))
    for cmd in stages:
        subprocess.run([sys.executable, "-um", *cmd], check=True)
    assert manifest(targets) == Path(RESULT).read_text()
    print("identical", len(targets), "passed True")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pack", type=Path)
    g.add_argument("--reproduce", action="store_true")
    args = p.parse_args()
    if args.reproduce:
        rebuild()
    else:
        pack(args.pack)
