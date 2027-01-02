# Один каталог с разными схемами наклеек

Один файл весов обслуживает 14 наборов с 84 изображениями. Для посуды и островов заданы **две разные схемы наклеек**. При одном названии в двух наборах сеть выбирает по наблюдению сверху или останавливается. [На 20 столах](u344/results.json) верны состав и первое решение в 120/120 запросов. Это испытания отдельных навыков. Серии полных сборок опубликованы с указанием конкретных весов.

[Скачать код, веса и примеры](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-multi-u343/multi/SO101-unseen-multi-u343.zip?download=true) · [Модель U343](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-multi-u343/multi/u343.pt?download=true) · [Общий пакет для регистрации](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-multi-u343/multi/u297-package.pt?download=true) · [Исходный каталог U318](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/unseen-multi-u343/multi/u318.pt?download=true)

## Как устроен выбор

* При регистрации [модуль для коробок](../../layout_catalogue.py) один раз получает образцы 24 наклеек, шесть подписей и схему наклеек, заданную относительно самого кубика. Для разных запросов один кубик может соответствовать разным четвертям. В память записываются зрительные признаки. При сборке таблица не передаётся сетям. Она нужна симулятору для изображения стола и независимой проверки результата.
* На такте управления кодировщик запроса в сети определяет имя. Если название встречается дважды, зрительная сеть получает образцы для обеих коробок. [Обученный блок](../../brain_act/name_evidence.py) использует оценку наличия четырёх деталей каждого комплекта. По тексту, верхним кадрам и памяти мозг выбирает цель, место сборки и действие. Место сохраняется на время попыток. Оценка наличия деталей берётся из первого кадра. Наблюдение за результатами продолжается в ходе работы.
* [Память ACT](../../brain_act/layout_memory.py) обращается к образцам по полученной цели. На каждом такте ACT вычисляет шесть углов по кадру кисти, углам, цели и памяти. При STOP команда в приводы не уходит. [Проверка передачи данных](../../neural_trial.py) требует точного совпадения полученных команд с выходом ACT после ограничения пределов.

## Что удалось воспроизвести на этих весах

| Испытание | Результат |
|---|---:|
| [Верхняя камера](u344/results.json), 6 запросов на каждой из 20 раскладок | 120/120 |
| В том числе отказ при отсутствии запрошенных деталей | 24/24 |
| [Сторона и поворот захваченного кубика](u344/held.json), 6 целей на каждом из 96 видов | 576/576 |
| [Одинаковые названия](u345/results.json), один возможный комплект, первая цель | 64/64 |
| Те же случаи, правильная цель и точный состав | 63/64 |
| Два подходящих комплекта или ни одного, STOP | 32/32 |

В опыте U345 с seed 90148921 использованы краб и парусник. В сцене 61 сеть насчитала четыре части парусника при трёх на столе. Часть на столе оценивалась по физически нанесённой картинке. В опытах U344 и U345 двигатели не запускали. [Протоколы и затраты](MULTI_LOG.md). Полная серия [собак](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-open-u329/experiments/unseen/DOGS.md) проверялась на U318. [Фрукты и перенос на новые иллюстрации](https://github.com/goodfellovv/so101-puzzle-brain-act/blob/unseen-kits-u285/experiments/unseen/REPORT.md) проверялись на U285. У моделей разные каталоги образцов.

## Пересобрать модель из распакованного архива

Нужны Linux, Python 3.12 и OSMesa. Архив включает веса, изображения и код. Исходные пользовательские архивы собак и сказок не требуются.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-neural.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python layout_catalogue.py --existing checkpoints/unseen/u318.pt --package checkpoints/unseen/u297-package.pt \
    --kit data/unseen/kitchen.zip experiments/unseen/cards/kitchen.json experiments/unseen/u334/layout.json \
    --kit data/unseen/islands.zip experiments/unseen/cards/islands.json experiments/unseen/u343/islands.json \
    --output tmp/u343.pt
cmp tmp/u343.pt checkpoints/unseen/u343.pt
python -m training.unseen_multi_check render
python -m training.unseen_multi_check shared
cmp outputs/unseen/u345/results.json experiments/unseen/u345/results.json
```

Контрольная сумма SHA-256 U343 равна `0db82cca61769b849989fe76fdc3669fc82a22c0c050500dddbb441e471357cc`. Алгоритм регистрации оставляет все 522 тензора U318 неизменными и добавляет шесть тензоров признаков. Для своей коробки используйте [формат данных](LAYOUT.md) и добавьте следующее описание в отдельном вызове. Укажите свободное имя выходного файла.

```bash
python layout_catalogue.py --existing checkpoints/unseen/u343.pt --package checkpoints/unseen/u297-package.pt \
    --kit new.zip names.json sides.json --output checkpoints/my-cubes.pt
python evaluate.py --distribution unseen-stickers-v1 --factory reference_policy:load \
    --checkpoint checkpoints/my-cubes.pt --kit new.zip names.json --sticker-map sides.json --out runs/new
```

Проверены кубики ребром 40 мм с шестью картинками, у каждой по одной уникальной четверти на каждом кубике. Отдельные схемы применимы к дополнительным коробкам каталога. Для двух базовых комплектов, фруктов и сказок, в этой версии меняется только расположение кубиков на столе. Модель опирается на демонстрации, специализированную память и однопредметные команды. Все проверки проведены в MuJoCo.
