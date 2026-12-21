# Deep OKHS. Какие моды нужны для прогноза?

Мы знаем начало траектории и хотим предсказать её продолжение. Deep OKHS переводит состояние системы в набор признаков, динамику которых можно приближённо описать линейным уравнением. В этом представлении выделяются **моды** — составляющие движения со своим законом изменения во времени.

Мы проверяем, какие моды стоит сохранить, если для прогноза можно использовать только две или четыре координаты. На семи системах из диплома выбор по одним собственным числам часто давал большую ошибку. Лучший способ выбора зависит от того, можем ли мы дообучить модель.

[Краткие выводы](reports/SUMMARY.md) · [Ход исследования и графики](reports/REPORT.md) · [Диплом](st105955_diplom.pdf) · [Проверки кода](reports/AUDIT.md)

## С чего начать

| Что хочется понять | Где посмотреть |
|---|---|
| Как мы воспроизвели диплом и что пришлось уточнить самим | [Исходные опыты](BASELINE.md) и [калибровка](CALIBRATION.md) |
| Как выбрать одну пару мод для всех траекторий | [Быстрый отбор по нескольким моментам времени](results/cheap-modes/REPORT.md) |
| Как выбрать пару для конкретного начального состояния | [Первый метод](results/individual-modes/REPORT.md) и [улучшенный критерий](results/utility/REPORT.md) |
| Что изменилось, когда мы стали обучать модель по ошибке будущего | [Совместное обучение](results/joint/REPORT.md) и [пример с маятником](results/joint/pendulum.png) |
| Сколько координат оставить и нужны ли полиномы | [Две и четыре координаты](results/limited/REPORT.md) и [роль полиномов](results/polynomials/REPORT.md) |
| Что даёт выбор мод прямо во время обучения | [Свободный выбор](results/selected/REPORT.md) и [выбор при разных начальных состояниях](results/selected/choices.png) |
| Что даёт обучение двух общих мод и подбор ещё двух для каждой траектории | [Метод «2+2»](results/common-pair/REPORT.md) и [карта выбора](results/common-pair/choices.png) |

В отчётах есть команды запуска и подробные таблицы. Быстро сравнить результаты помогут графики [выбора пары](results/utility/comparison.png), [дообучения](results/joint/changes.png), [размерности](results/limited/ranks.png), [полиномов](results/polynomials/effects.png) и [выбора мод при обучении](results/selected/comparison.png).

## Как получить прогноз

Пример для системы Стюарта–Ландау. Известны только две координаты начального состояния. Запустите команду из корня проекта в подготовленном окружении Python 3.12 с сохранёнными весами.

```sh
.venv/bin/python src/utility_predict.py results/utility/new/stuart_landau/53_model.npz -0.88676185 -1.4609347
```

Последние два числа задают начальное состояние. Программа выводит выбранные моды и прогноз физических координат по времени. Для примера с прежним способом выбора передайте ему те же координаты. В этих двух запусках разные исторические данные, поэтому по одному примеру нельзя судить о преимуществе метода.

```sh
.venv/bin/python src/individual_predict.py results/individual-modes/confirmation/models/stuart_landau/53.npz -0.88676185 -1.4609347
```

Если известен целый начальный отрезок траектории, используйте [прогноз по предыстории](CALIBRATION.md), [свободный выбор мод](results/selected/REPORT.md) или [прогноз «2+2»](results/common-pair/REPORT.md).

## Проверки

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/check.py
```

В `src/` лежит код обучения, прогноза и анализа, в `tests/` — тесты. В `results/` у каждого опыта своя папка с данными и отчётом. Общие выводы собраны в `reports/`, ранние версии кода — в `archive/`.

[Зависимости](requirements.txt) · [Описание 12 систем](results/modal-pool/CATALOG.md) · Подробные таблицы для [выбора пары](results/utility/TABLES.md), [совместного обучения](results/joint/TABLES.md), [размерности](results/limited/TABLES.md), [полиномов](results/polynomials/TABLES.md) и [выбора при обучении](results/selected/TABLES.md).

<details>
<summary>Как заново построить графики и таблицы по сохранённым данным</summary>

Эти команды перезаписывают соответствующие графики и таблицы. Для просмотра готовых результатов достаточно ссылок выше.

```sh
.venv/bin/python src/project_figures.py
.venv/bin/python src/individual_report.py results/individual-modes
.venv/bin/python src/joint_report.py
.venv/bin/python src/limited_report.py
.venv/bin/python src/polynomial_report.py
.venv/bin/python src/utility_report.py
.venv/bin/python src/selected_report.py
```

</details>
