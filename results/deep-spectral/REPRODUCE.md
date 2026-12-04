# Запуск из корня проекта

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python src/deep_spectral.py --output results/deep-spectral-repeat
.venv/bin/python src/deep_spectral_report.py --folder results/deep-spectral-repeat
```

CSV scores.csv содержит все индивидуальные метрики. В каталогах seed хранятся тестовые данные и отдельные папки моделей с весами, прогнозами, матрицей восстановления и историей обучения. Для создания графика и отчёта заново проверяется дальняя MSE по сохранённым прогнозам.
