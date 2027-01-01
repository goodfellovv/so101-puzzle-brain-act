"""U222. Rebuild the approach and idle projections from their training evidence."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from training.unseen_extension_data import D, M, digest, manifest

CFG = D / "u221.json"
INPUTS = "unseen-approach.sha256"
OUTPUTS = "unseen-approach-models.sha256"


def paths():
    cfg = json.loads(CFG.read_text())
    assert set(cfg) == {"rest"}
    data = [CFG, D / "u214.pt", Path("data/closed/attention.npy")]
    models = [M / "u205-package.pt"]
    targets = [M / "u216.pt", M / "u221-package.pt"]
    if cfg["rest"]:
        data.extend([Path("data/closed/pairs.npy"), D / "u218.npy"])
        targets.append(M / "u218.pt")
    return cfg, data, models, targets


def pack(dest):
    cfg, data, models, targets = paths()
    guide = f"""# Обучение модулей U221

Для повтора используйте чистую копию проекта с установленными зависимостями
из requirements-neural.txt. Распакуйте этот архив в корень проекта.
Скачайте checkpoints/unseen/u205-package.pt из раздела моделей.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --check {INPUTS}
python -m training.unseen_joint_data --reproduce
sha256sum --check {OUTPUTS}
```

В u214.pt сохранены входы выходного слоя ACT, учебные цели для первых пяти
суставов и индексы относящихся к ним строк в матрице выходов. Они достаточны
для повторения регрессии U216. Порядок их получения указан в
training/unseen_approach.py. В attention.npy лежат учебные записи положений и
команд для идентификации элементов внимания. При выборе новой сети контроля
возврата в архив включены исходные пары и тройки фрагментов верхней камеры
с варьируемым креплением и начальными углами. Контрольные серии сборки для
обучения не используются. Пакет U205 восстанавливается отдельно.
"""
    assert not dest.exists()
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for path in data:
            z.write(path)
        z.writestr("unseen-approach.md", guide)
        z.writestr(INPUTS, manifest(data + models))
        z.writestr(OUTPUTS, manifest(targets))
    with ZipFile(tmp) as z:
        assert not z.testzip() and len(z.namelist()) == len(data) + 3
    tmp.rename(dest)
    print(cfg, dest, dest.stat().st_size, digest(dest))


def reproduce():
    cfg, data, models, targets = paths()
    assert manifest(data + models) == Path(INPUTS).read_text()
    assert not any(t.exists() for t in targets)
    import torch

    from training.kit_data import prepare
    from training.unseen_approach import solve
    from training.unseen_joint_release import KEY, PROJECTION, SOURCE, save
    from training.unseen_texture import read

    prepare()
    with torch.inference_mode():
        original = read(SOURCE)["core"]["base"][KEY]
        candidate = solve(original, read(D / "u214.pt"))
        torch.save(candidate, PROJECTION)
    if cfg["rest"]:
        from training.unseen_return import train

        train()
    save(**cfg)
    assert manifest(targets) == Path(OUTPUTS).read_text()
    print("identical", len(targets), "passed True", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pack", type=Path)
    g.add_argument("--reproduce", action="store_true")
    args = p.parse_args()
    if args.reproduce:
        reproduce()
    else:
        pack(args.pack)
