# Дообучение двух сетей для выбора места сборки

Исходный чекпоинт — [A03](https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f9b9dc852363a2e7c056c8bf4a53bbc872c729c7/robust/policy.pt), проверенный в серии A06. Предыдущая ветка сохранена под тегом [neural-light-view-a06](https://github.com/goodfellovv/so101-puzzle-brain-act/tree/neural-light-view-a06). В этой ветке граф исполнения описан в [floating.py](../../brain_act/floating.py), [adapted.py](../../brain_act/adapted.py) и [neural.py](../../brain_act/neural.py). Для управления не импортируются модули обучения.

## Подготовка

Выполняйте из корня репозитория в отдельном окружении Python 3.12 с установленной OSMesa. Для сборки только из готовых весов см. [запуск](../../README.md).

```bash
python -m pip install -r requirements-train.txt
export MUJOCO_GL=osmesa LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p downloads data/float checkpoints/robust checkpoints/float outputs/float
base=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f9b9dc852363a2e7c056c8bf4a53bbc872c729c7/robust
curl -fL "$base/policy.pt" -o checkpoints/robust/policy.pt
echo 'c32f3d6d4b620ce088d1ab628bf6b819c248a9723723a983ccc0d5c32ec24b98  checkpoints/robust/policy.pt' | sha256sum --check
data_url=https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/neural-free-assembly/floating
curl -fL "$data_url/training.zip" -o downloads/training.zip
echo 'a0a3375cce957afe1da43115c5dacac4062231a8ebd7b02046c7db720ceee634  downloads/training.zip' | sha256sum --check
python -m zipfile -e downloads/training.zip .
```

## Отдельные способности и сборка F13

Запускайте по очереди. Нужны учебные состояния D040 и D048, демонстрации motor2 и файлы из data/float. Все они включены в архив. Контрольные положения кисти меняются при проверке освещения и места, но могут повторяться в разных экспериментах. Для независимой приёмки генерируются отдельные новые эпизоды.

```bash
python -m training.float_board
python -m training.float_site
python -m training.float_contact
python -m training.float_actions --neighbors
python -m training.float_release --heldout
python -m training.float_bundle f13
cp checkpoints/float/f13.pt checkpoints/float/policy.pt
python -m training.float_trial checkpoints/float/f13.pt 6
python -m training.float_trial checkpoints/float/f13.pt 7
```

* В [мозге](../../brain_act/floating.py) SiteHead получает внимание к четырём деталям от обученного зрительного энкодера. В [обучении](../../training/float_site.py) значение каждого зрительного токена подгоняется по 32 положениям с небольшими смещениями. Это усреднение целевых оценок занятости для дискретных признаков. Оценки места и чтение координат обучаются линейной регрессией. Приоритеты заданы на обучении с учётом того, что обычно первым снимается кубик 0. Применяется локальное внимание вокруг лучшей гипотезы. Веса локальности и совместимости временных мест с рисунком заданы при обучении по разметке.
* Есть 165 гипотез в области центров x от 188 до 220 мм и y от −86 до +86 мм в системе стола. Это область центров рисунка, а исходные положения кубиков имеют полное прежнее распределение. На выходе внимания получается непрерывная пара координат в метрах. Мозг один раз выбирает и запоминает место. ACT получает эти два числа от мозга как часть цели. Память места сохраняется при смене кубика и сбросе памяти движения. Вызовов поиска на столе до сети нет.
* Проверка результата FreeBoard использует линейный слой для выборки четырёх фрагментов верхнего RGB по выбранному центру. Слой обучается проекциям при исходной калибровке камер, а свёрточная сеть учится отличать требуемый вид от ошибок, включая неполные картинки, неправильные грани, повороты и сдвиги. Для генерации каждого из 4800 учебных и 768 проверочных примеров центр меняется независимо.
* У ACT дообучен зрительный слой, отвечающий за удержание. Текущий кадр кисти, углы, внутренний код и выбранная цель действуют через общую проекцию Transformer на 16×6 абсолютных команд. В проекции заново подогнаны параметры для новых целей по демонстрациям постановки. Входы помимо шести углов и цели включают признаки реального для этого такта RGB кисти. Выход для данного такта выбирает рекуррентная сеть. Программный цикл не меняет фазу и не добавляет поправок к выходу.
* [Обучающий код](../../training/float_teacher.py) переносит записанные демонстрации в другие части стола с помощью кинематики. F07 и F12 меняют метки для обучения по результатам падений и контактам с уже лежащими деталями. Эти файлы не нужны исполнителю. Тест float_release фиксирует наблюдение и проверяет только постановку с заданным запросом из учебного состояния. Выбор запроса и места проверяется отдельно в полном контуре.

## Повторное получение данных

Для регенерации используйте новое рабочее дерево с исходными data/D040.npz, data/D048.npz, data/hierarchy/motor2.npz и пустым каталогом data/float. Исходные три файла присутствуют также в [архиве N55](https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/neural-control/neural/neural-training.zip). Потребуются базовые веса и созданные выше каталоги.

```bash
python -m training.float_data
python -m training.float_board
python -m training.float_contact
python -m training.float_site
python -m training.float_calibration
python -m training.float_neighbors
python -m training.float_actions --neighbors
python -m training.float_bundle f13
```

Для воспроизведения F02 используйте `python -m training.float_actions --full`. Для F03 и F04 выполните `python -m training.float_actions` и `python -m training.float_release`, затем запустите `python -m training.float_dynamics` для F06, пока файл release.npy ещё содержит результаты F04. Для воспроизведения F07 и F09 используйте `python -m training.float_actions --calibrate` вместе с `python -m training.float_release --adapt`. Для каждого этапа сохраняйте свою копию decoder.pt перед следующим обучением. Подбор критериев и результаты находятся в [журнале](README.md).
