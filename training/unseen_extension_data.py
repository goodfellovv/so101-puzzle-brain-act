"""U192. Package pre-acceptance evidence and rebuild the exact U191 update."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

D = Path("data/unseen")
M = Path("checkpoints/unseen")
CFG = D / "u191.json"
BASE = M / "u137-package.pt"
OUT = M / "u191-package.pt"
SHA = "unseen-extension.sha256"
OUTPUTS = "unseen-extension-models.sha256"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(paths):
    return "".join(f"{digest(path)}  {path}\n" for path in paths)


def config():
    cfg = json.loads(CFG.read_text())
    assert cfg["utility"] is False
    assert cfg["field"] in ("u179", "u189")
    assert cfg["motor"] in (None, "u175", "u186")
    return cfg


def inventory(cfg):
    files = [CFG, D / "u179.npy", D / "u180.npy"]
    inputs, outputs = [BASE], [M / "u179.pt", OUT]
    if cfg["field"] == "u189":
        files.extend((D / "u189.npy", D / "u190.npy"))
        outputs.append(M / "u189.pt")
    if cfg["motor"]:
        files.extend((D / "u174.npz", Path("data/closed/attention.npy")))
        inputs.append(M / "u146.pt")
        outputs.append(M / (cfg["motor"] + ".pt"))
        if cfg["motor"] == "u186":
            files.append(D / "u185.npz")
    return files, inputs, outputs


def pack(dest):
    cfg = config()
    files, inputs, outputs = inventory(cfg)
    guide = f"""# Воспроизведение U191

Используйте чистую копию проекта и версию PyTorch из requirements-neural.txt.
Распакуйте ZIP в корень копии. Из раздела моделей потребуются
{", ".join(str(x) for x in inputs)}. Их контрольные суммы включены.
Результаты испытаний на новых раскладках не участвуют.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c {SHA}
python -m training.unseen_extension_data --reproduce
sha256sum -c {OUTPUTS}
```

U179 сохраняет ответы нескольких вариантов внимания на 600 учебных
сценах. На каждой строке идут четыре признака наличия деталей, количество,
контрольная ошибка фокуса и группы из пяти ответов. Порядок вариантов
задаёт training/unseen_span.py. U180 используется для отдельной проверки.
При дальнейшем расширении U189 и U190 имеют ту же структуру.
Двигательные входы для принятого изменения включаются только при выборе
нового декодера. Полная конфигурация записана в data/unseen/u191.json.

В архиве можно повторить выбор параметров, обучение изменённых выходов
ACT при их наличии и сборку пакета. Для вычисления зрительных ответов с
нуля понадобятся исходные обучающие модели и заново отрисованные сцены.
"""
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for path in files:
            z.write(path)
        z.writestr("unseen-extension.md", guide)
        z.writestr(SHA, manifest(files + inputs))
        z.writestr(OUTPUTS, manifest(outputs))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for path in files:
            assert z.read(path.as_posix()) == path.read_bytes()
    tmp.replace(dest)
    print(cfg, dest, dest.stat().st_size, digest(dest), flush=True)


def reproduce():
    cfg = config()
    files, inputs, outputs = inventory(cfg)
    assert Path(SHA).read_text() == manifest(files + inputs)
    assert not any(x.exists() for x in outputs)
    import numpy as np
    import torch

    from training.unseen_extension import save
    from training.unseen_span import fields, results, select_field, wider_field
    from training.unseen_texture import read

    def stats(i):
        return results([np.load(D / f"u{i}.npy", allow_pickle=False)])[0]

    old = read(BASE)["core"]["field"]
    chosen = select_field(stats(179))
    assert chosen is not None
    top = torch.cat([old, fields(old)[chosen - 1]], 1)
    torch.save(top, M / "u179.pt")
    for idx, factor in [(180, 0.95)] + (
        [(189, 0.90), (190, 0.90)] if cfg["field"] == "u189" else []
    ):
        base, selected = stats(idx)
        assert np.all(selected <= base * [factor, 1, 1, 1])
    if cfg["field"] == "u189":
        torch.save(torch.cat([top, wider_field(old)], 1), M / "u189.pt")
    if cfg["motor"] == "u175":
        from training.unseen_exit_fit import run

        run(dev=False)
    if cfg["motor"] == "u186":
        from training.unseen_exit_wide import run

        run("fit")
    save(cfg)
    assert Path(OUTPUTS).read_text() == manifest(outputs)
    print("identical", len(outputs), "passed True")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for_action = p.add_mutually_exclusive_group(required=True)
    for_action.add_argument("--pack", type=Path)
    for_action.add_argument("--reproduce", action="store_true")
    args = p.parse_args()
    if args.reproduce:
        reproduce()
    else:
        pack(args.pack)
