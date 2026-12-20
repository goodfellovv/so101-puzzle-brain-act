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
data_url=https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/1da26cb22f11de2826332998b41332dc95fb43b2/floating
curl -fL "$data_url/training.zip" -o downloads/training.zip
echo '05bf393386940f5970a7f59a2e949dc53aa4b5bd94b16d0aa229584ca6b14bd8  downloads/training.zip' | sha256sum --check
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

## Диагностика, приоритет места и обучение на границах

После F13 можно воспроизвести парные контрольные опыты F19–F23. В файле workspace.npy находятся 810 учебных испытаний. Каждый из 30 вариантов удержания проверен в девяти местах с тремя наборами начальных условий. Поля каждой записи — индекс точки, код постановки, индекс удержания, две координаты места в метрах, зашумлённая и истинная оценки сдвига в захвате в мм, две компоненты конечного отклонения в мм. Зазоры соседей и ориентации при испытании отклоняются от точных. Места 188, 204, 220 мм по X и −86, 0, 86 мм по Y используются для разметки устойчивости. Реальные цели мозга непрерывны внутри этого диапазона.

~~~bash
# Два первых запуска можно пропустить при использовании опубликованного архива.
python -m training.float_workspace
python -m training.float_workspace --refit
python -m training.float_quality
python -m training.float_actions --edges
python -m training.float_release --new
python -m training.float_release --new --edges
python -m training.float_release --edges
~~~

Первый опыт измеряет фактические отклонения по двум осям. При повторном запуске с параметром `--refit` сглаженная оценка систематической ошибки в области стола используется в учебном генераторе демонстраций. Зазоры в вариантах, где часты столкновения с соседом, отдельно ограничены по результатам F12 и F19. Контроль F22 на тех же состояниях показывает, насколько улучшены сами метки. Обучение общей проекции с этими метками идёт через `float_actions --edges`. В двух проверках с `--new` меняются ракурсы и цели относительно F13. Одинаковые для пары параметры позволяют сравнить исходную и новую проекции.

В `float_quality` вероятность ошибки оценивается по исходным 810 падениям для всех узлов, затем интерполируется между ними для обучения начальных оценок внимания. Точность выборки расположения определяется отдельно на 192 стартовых кадрах. При выполнении задачи дополнительные файлы с координатами, демонстрациями и результатами экспериментов не загружаются.

Опыты F16, F17, F18 и F20 используют отладочные записи, которые создаются при запуске `training.float_trial`. Команды для их разбора — `python -m training.float_trace`, `python -m training.float_bias`, `python -m training.float_edges`, `python -m training.float_station`. Первый скрипт также сравнивает с промежуточной F11. Чтобы создать её, после `training.float_actions --calibrate` запустите `python -m training.float_bundle f11`, затем пройдите оба отладочных эпизода с этим файлом. Перед сборкой F13 снова выполните `training.float_actions --neighbors`.

Чтобы получить версию F24, оставьте decoder.pt из F13.

~~~bash
python -m training.float_bundle f24 --quality
cp checkpoints/float/f24.pt checkpoints/float/policy.pt
python -m training.float_trial checkpoints/float/f24.pt 6
python -m training.float_trial checkpoints/float/f24.pt 7
~~~

Параметр `--edges` у команды упаковки позволяет вместо этого собрать экспериментальный вариант с проекцией F23. В F24 она не включена.

## Сборка F26

После варианта F24 используйте те же данные. Оба опыта на постановку используют разные места и изображения, но исходные состояния удержания D040 и D048 остаются общими. Перед регрессией проекции с параметром `--shrink` вклад эмпирического смещения F22 в разметку демонстрации умножается на 0,08 + 0,92 × (Y / 86 мм)². Так влияние редких граничных промахов на обучение около середины стола становится меньше. На исполнении эта формула отсутствует.

~~~bash
python -m training.float_actions --shrink
python -m training.float_release --new --shrink
python -m training.float_release --shrink
python -m training.float_bundle f26 --quality --shrink
cp checkpoints/float/f26.pt checkpoints/float/policy.pt
python -m training.float_trial checkpoints/float/f26.pt 6
python -m training.float_trial checkpoints/float/f26.pt 7
~~~
