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

## Диагностика ошибок после F27

Сравнения F28–F31 не меняют F26. Вариант F29 остановлен без сохранения замены. Вариант F30 с увеличенной детализацией не прошёл физический контроль F31. Для проверки и регенерации данных можно выполнить следующие команды после получения F26. Первые две выборки для команды float_diagnose создаются при запуске обеих проверок с параметром `--shrink`.

~~~bash
python -m training.float_diagnose
python -m training.float_wrist
python -m training.float_fine
python -m training.float_usage
python -m training.float_release --new --shrink --fine
python -m training.float_release --shrink --fine
~~~

В F32–F35 проверяют цепочку из четырёх постановок. Начальные запросы и удержания задают из демонстраций, а положения всех ранее выпущенных деталей переходят между постановками с накопившимися погрешностями. Начальные грани, перенос и переворот в этом тесте не проверяются. Окончательная оценка полной сборки всегда требует отдельного запуска evaluate.py.

~~~bash
python -m training.float_chain 0
python -m training.float_chain 1
python -m training.float_chain --report
python -m training.float_margin
python -m training.float_survival
python -m training.float_chain 0 --paired
python -m training.float_chain 1 --paired
~~~

В `chains.npy` первая ось соответствует сетке 3×7, вторая — одному из 16 сочетаний состояний захвата, третья — номеру постановки. В последней оси записаны индекс сочетания, две координаты места, клетка, запрос, два значения смещения (метка и предсказание), две ошибки по координатам и одна по углу, а также четыре отметки о результате по клеткам. В `pair_sites.npy` хранятся предсказанные по новым RGB центры для парной проверки, в `paired0.npy` и `paired1.npy` — соответствующие исходы.

## Обучение выбора захвата и перехвата F37

В этом эксперименте используются исходы F25 и F32 при неизменной архитектуре исполнения. На обучении берём только допустимые завершения, известные сети F26. Для оценки риска нужны данные о правильности детали в конце цепочки и исходах изолированной постановки. Для каждой ориентации подбирается последовательность переориентаций с тем же или меньшим числом переворотов и с учётом этого риска. Полученными метками обучаются два классификатора внутри ACT. Слой contact.motor принимает клетку, ориентацию и память о предыдущем захвате. Слой strategy.effort отвечает за выбор варианта подхода к предмету. Выбор производится двумя нейронными слоями на основе RGB и цели. В графе исполнения нет поиска последовательности, расчёта стоимости или таблицы из экспериментов.

Для воспроизведения F37 из опубликованной F26 можно сразу загрузить веса и дополнительные данные. Содержимое распаковывайте в отдельный клон. Нужен также архив training.zip из начала инструкции для испытаний в физике. Запускать в окружении с зависимостями и переменными выше.

~~~bash
mkdir -p downloads checkpoints/float
model=https://huggingface.co/goodfellovv/so101-puzzle-brain-act/resolve/f0addbb20ae1d2fa1cbf7c7be5e75f1f26aaddab/floating
data=https://huggingface.co/datasets/goodfellovv/so101-puzzle-brain-act-data/resolve/035ebd8f9ceef85be3efb696fcdbd7c35d45516b/floating
curl -fL "$model/f26.pt" -o checkpoints/float/f26.pt
curl -fL "$data/sequence.zip" -o downloads/sequence.zip
echo 'e419c4c0912c5b69d15c473d780253974747c45c16c5eb243996c62ed6e482f5  checkpoints/float/f26.pt' | sha256sum --check
echo 'a5a1a1e7af8844e8ead55231b5530b6afebbf53127cecac1f91b8dcd65c75ca3  downloads/sequence.zip' | sha256sum --check
python -m zipfile -e downloads/sequence.zip .
python -m training.float_route
python -m training.float_decisions
python -m training.float_decisions 26
python -m training.float_decisions 37
python -m training.float_trial checkpoints/float/f37.pt 6
python -m training.float_trial checkpoints/float/f37.pt 7
~~~

Полученные данные на двух отладочных сценах и парные испытания терминальной постановки не смешиваются с независимой приёмкой. Для нового испытания запускайте evaluate.py с нужным файлом весов. Не подбирайте seed по результату и не переобучайте сеть на журнальных файлах приёмки.

## Соседние детали и F40

Дополнительные демонстрации для F40 получены на исходных состояниях D040 и D048 с предыдущими положениями деталей из парной проверки F37. В этом эксперименте итоговые отклонения F37 стали частью разметки F39, поэтому повторное сравнение на том же наборе F37 является диагностикой. Результат на новой десятке отделён от этой проверки. Для повторного получения проекции потребуются F37, данные F37 и исходный checkpoint A03. Запускайте по очереди из корня проекта.

~~~bash
python -m training.float_gap 0
python -m training.float_gap 1
python -m training.float_gap --report
python -m training.float_actions --gap
python -m training.float_bundle f40 --gap
python -m training.float_decisions 40
python -m training.float_release --new --shrink --gap
python -m training.float_trial checkpoints/float/f40.pt 6
python -m training.float_trial checkpoints/float/f40.pt 7
~~~

Варианты для обучения выбираются по физическим пробам в MuJoCo. При исполнении не подключаются ни оптимизатор, ни геометрия демонстраций, ни набор сдвигов. Новые веса заменяют только проекцию ACT, входы и выходы двух сетей не меняются.

## Сравнение раскрытия пальцев и выбор перехвата F45

Вариант F40 прошёл отдельные проверки, но не выполнил условие двух полных отладочных сборок. В опытах F42 и F43 проверяются ошибки поворота и влияние скорости раскрытия захвата на последнюю постановку. Команда `float_confirm` требует предварительного прохождения отладочной сцены 7 с весами F26, F37 и F40 на этой машине.

~~~bash
python -m training.float_confirm
python -m training.float_open 0
python -m training.float_open 1
python -m training.float_open --report
~~~

Вариант F45 исходит непосредственно из F26. Для обучения достаточно файла f26.pt и sequence.zip из раздела об F37. Для проверок в физике также требуется training.zip. Изменения F40 и F43 в F45 не вошли. Два классификатора внутри ACT учатся на вариантах с учётом риска окончательной постановки и длительности последовательности. При большом риске предпочтительно сделать дополнительный переворот. Во время исполнения работают выученные веса. Зрительный энкодер, позы, проекция абсолютных углов и мозг остаются такими же, как в F26.

~~~bash
python -m training.float_trade
python -m training.float_decisions --weighted
python -m training.float_decisions 45
python -m training.float_trial checkpoints/float/f45.pt 6
python -m training.float_trial checkpoints/float/f45.pt 7
~~~
