"""Recompute all MSEs from saved forecasts and build the comparison report."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from dynamics import CASES, PAPER

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['Kernel DMD','OKHS','Deep OKHS']
NAMES = {'linear':'Линейная','logistic':'Логистическая','lotka':'Лотки–Вольтерры',
         'quadratic':'Квадратичная','pendulum':'Нелинейный маятник',
         'van_der_pol':'Ван-дер-Поля','stuart_landau':'Стюарта–Ландау'}


def verify(folder):
    rows = json.loads((folder/'results.json').read_text())
    config = json.loads((folder/'config.json').read_text())
    assert len(rows) == len(config['systems'])*len(config['seeds'])
    for row in rows:
        path = folder / row['system'] / f"seed-{row['seed']}"
        with np.load(path/'data.npz') as data, np.load(path/'forecasts.npz') as fc:
            np.testing.assert_array_equal(fc["methods"], METHODS)
            assert fc["predictions"].shape == (len(METHODS), *data["test"].shape)
            mask = ~fc['prefix']
            actual = data['test'][:,mask,:]
            assert np.isfinite(fc['predictions']).all()
            for pred, method in zip(fc['predictions'],METHODS):
                np.testing.assert_allclose(np.mean((pred[:,mask,:]-actual)**2),
                                           row['mse'][method],rtol=1e-12,atol=0)
        history = np.genfromtxt(path/'history.csv',delimiter=',',names=True,ndmin=1)
        best = np.argmin(history['validation_mse'])
        assert int(history['epoch'][best]) == row['best_epoch']
        assert all((path/file).exists() for file in ['learning.png','forecast.png','best.pt'])
    return rows


def main():
    names = ['reproduction-01','reproduction-02','comparison']
    records = {name:verify(ROOT/'results'/name) for name in names}
    folder = ROOT/'results'/'comparison'
    extension = ROOT/'results'/'comparison-extension'
    records[extension.name] = verify(extension)
    def settings(path):
        config = json.loads((path/'config.json').read_text())
        return {k:v for k,v in config.items() if k not in ('run','systems')}
    assert settings(folder) == settings(extension)
    control = records['comparison'] + records[extension.name]
    expected = {(case,seed) for case in CASES for seed in settings(folder)['seeds']}
    assert {(r['system'],r['seed']) for r in control} == expected
    assert len(control) == len(expected)
    with (folder/'all_scores.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['run','system','seed','method','test_mse','paper_mse'])
        for run,rows in records.items():
            for row in rows:
                for method in METHODS:
                    writer.writerow([run,row['system'],row['seed'],method,row['mse'][method],row['paper'][method]])
    fig, axes = plt.subplots(2,4,figsize=(16,8.5))
    axes = axes.ravel()
    axes[-1].set_visible(False)
    lines = ['# Как наши исходные результаты соотносятся с таблицей 1 диплома Н. Д. Киреева',
             '', 'В столбцах «Медиана», «Мин.» и «Макс.» показаны наши три запуска для каждой системы. MSE — средний квадрат ошибки по будущим моментам, координатам и траекториям. Чем меньше, тем лучше. Для первых трёх исследованных систем использована серия comparison, для остальных четырёх — comparison-extension. Данные и настройки отличаются от авторских, поэтому последний столбец служит ориентиром.','',
             '| Система | Метод | Медиана | Мин. | Макс. | Диплом |',
             '|---|---|---:|---:|---:|---:|']
    for ax,(name,paper) in zip(axes,PAPER.items()):
        rows = [r for r in control if r['system']==name]
        for i,method in enumerate(METHODS):
            values = [r['mse'][method] for r in rows]
            median = np.median(values)
            lines.append(f'| {NAMES[name]} | {method} | {median:.5g} | {min(values):.5g} | {max(values):.5g} | {paper[i]:.5g} |')
            ax.scatter(i+np.linspace(-.09,.09,len(values)),values,c='#347ca5',s=26,label='Запуск' if i==0 else None)
            ax.scatter(i+.22,paper[i],marker='x',c='#c35629',s=48,label='Диплом' if i==0 else None)
        ax.set_title(NAMES[name])
        ax.set_xticks(range(3),METHODS,rotation=20)
        ax.set_yscale('log')
        ax.set_ylabel('Тестовая MSE')
        ax.grid(axis='y',alpha=.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(folder/'comparison.png',dpi=150)
    plt.close(fig)
    lines += ['','## Как результат зависит от настроек и данных','',
              'Здесь сравниваем медианную MSE Deep OKHS. В первых двух сериях совпадают и данные, и начальные веса. В контрольной серии изменили и то и другое.','',
              '| Система | Adam, исходные seed | Adam + уточнение W, те же seed | Adam, контрольные seed |',
              '|---|---:|---:|---:|']
    for sys in dict.fromkeys(r['system'] for r in records['reproduction-01']):
        vals = [np.median([r['mse']['Deep OKHS'] for r in records[n] if r['system']==sys]) for n in names]
        lines.append('| '+NAMES[sys]+' | '+' | '.join(f'{x:.5g}' for x in vals)+' |')
    lines += ['', '## Какой метод точнее в наших условиях', '',
              'Для каждой системы сравниваются медианы трёх независимых запусков. '
              'Различие в абсолютной MSE между нашей задачей и дипломом зависит в том числе от масштаба траекторий.','']
    for name in CASES:
        group = [row for row in control if row['system'] == name]
        scores = {m:np.median([row['mse'][m] for row in group]) for m in METHODS}
        winner = min(scores,key=scores.get)
        ratio = scores['Deep OKHS']/scores['OKHS']
        lines.append(f"- {NAMES[name]}. Минимальная медианная MSE у {winner}. Отношение MSE Deep OKHS к OKHS равно {ratio:.3g}.")
    lines += ['', '## Интерпретация','',
              'В линейном примере уже исходная координата подчиняется замкнутому линейному закону. На нелинейных системах сети нужно найти подходящие функции состояния. На логистической системе и у Лотки–Вольтерры мы не смогли повторить опубликованную точность Deep OKHS. Без исходных данных и настроек автора нельзя установить одну причину расхождения.',
              '', 'Программа пересчитывает все MSE по сохранённым прогнозам и сверяет выбранную эпоху с журналом валидации. Отдельные запуски и методы приведены в all_scores.csv.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
