# Дополнительные эксперименты

В этой ветке находятся проверки P21–P24. Они не входят в принятую версию [Pixel v7](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/feature/pixel-act). Результаты и критерии приведены в [журнале](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/feature/pixel-act/experiments/pixel/README.md).

После обучения v7 на одном потоке и с той же версией симулятора подготовьте отладочные записи. Сцен приёмки здесь нет.

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for i in 1 2 3 4 5; do
    python pixel_trial.py checkpoints/pixel-v7.pt "$i"
    cp outputs/pixel/dev.npz "outputs/pixel/v7dev$i.npz"
done
python -m training.pixel_match
python -m training.pixel_alignment checkpoints/pixel-match.pt
python -m training.pixel_track
```

Проверка P22 завершится ошибкой, если новая голова прерывает реальный перенос. Для исследования неудачного варианта веса сохраняются перед проверкой. Следующие проверки запускаются независимо.

```bash
python -m training.pixel_pause checkpoints/pixel-track.pt
python -m training.pixel_stall checkpoints/pixel-track.pt
python -m training.pixel_clearance
python -m training.pixel_fine
python -m training.pixel_alignment checkpoints/pixel-fine.pt
```
