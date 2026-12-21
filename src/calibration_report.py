"""Rebuild matched baselines and figures for the locked evaluation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from calibrate import ROOT, source, prepare, mse
from operators import fixed_models, forecast
from dynamics import PAPER, CASES
from report import NAMES


def build(root):
    final = root/'forecast-aware-final'
    results = json.loads((final/'results.json').read_text())
    for r in results:
        case,seed = r['case'],r['seed']
        path = source(case,seed)
        selected = json.loads((path/'okhs_rank.json').read_text())
        d = prepare(case,seed)
        folder = final/case/f'seed-{seed}'
        with np.load(folder/'forecast.npz') as f:
            truth,t,p = f['truth'],f['time'],f['prefix']
            for name in ('original','calibrated','refined'):
                np.testing.assert_allclose(mse(f[name],truth,p),r[name],rtol=1e-12)
        predictions = {}
        for scale in set(selected['chosen_scale'].values()):
            okhs,dmd,info = fixed_models(d['x'],d['val'],t,p,.8,12,'cpu',scale)
            for name,model,discrete in [('OKHS',okhs,False),('Kernel DMD',dmd,True)]:
                if scale != selected['chosen_scale'][name]:
                    continue
                if not discrete:
                    assert info['selected_rank']==selected[str(scale)]['selected_rank']
                mat,read,encode = model
                init = encode(torch.as_tensor(truth[:,0])).numpy()
                predictions[name] = forecast(mat,read,init,truth[:,p],t,p,.8,discrete)
                r[name] = mse(predictions[name],truth,p)
        np.savez_compressed(folder/'baselines.npz',**predictions)
    with (final/'matched.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    fig,axes = plt.subplots(2,4,figsize=(15,7),layout='constrained')
    fig2,curves = plt.subplots(2,4,figsize=(15,7),layout='constrained')
    with (final/'validation.csv').open() as f:
        history = list(csv.DictReader(f))
    report = ['# Что изменилось после калибровки Deep OKHS','',
              'Первые три столбца с числами показывают исходную ошибку, результат настройки признаков и матрицы W и итог после уточнения амплитуд и выхода. Чем меньше средний квадрат ошибки (MSE), тем точнее прогноз. В таблице дана медиана трёх запусков, по 128 новых траекторий на каждый. Внутри запуска методы получают одинаковые данные. Числа из диплома приведены для ориентира, часть условий в нём не указана.','',
              '| Система | Исходный | Калибровка W и словаря | Полный вариант | OKHS | Kernel DMD | Диплом Deep OKHS |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for ax,cv,case in zip(axes.flat,curves.flat,CASES):
        group = [r for r in results if r['case']==case]
        numbers = [np.median([r[key] for r in group]) for key in ('original','calibrated','refined','OKHS','Kernel DMD')]
        report.append('| '+NAMES[case]+' | '+' | '.join(f'{v:.6g}' for v in numbers+[PAPER[case][2]])+' |')
        with np.load(final/case/'seed-41'/'forecast.npz') as f:
            for key,label in [('truth','Эталон'),('original','Исходный'),('refined','Калибровка')]:
                ax.plot(f['time'],f[key][0,:,0],label=label)
            ax.axvline(f['time'][f['prefix']][-1],color='.5',ls=':')
        ax.set_title(NAMES[case])
        cv.set_title(NAMES[case])
        for r in group:
            rows = [x for x in history if x['case']==case and int(x['seed'])==r['seed']]
            its = sorted({int(x['iteration']) for x in rows})
            scores = [min(float(x['validation_mse']) for x in rows if int(x['iteration'])==i) for i in its]
            cv.semilogy(its,scores,label=str(r['seed']))
        cv.set_xlabel('Итерация')
        cv.set_ylabel('Валидационная MSE')
    for fig_,grid,file in [(fig,axes,'forecasts.png'),(fig2,curves,'validation.png')]:
        grid.flat[0].legend()
        grid.flat[-1].set_visible(False)
        fig_.savefig(final/file,dpi=140)
        plt.close(fig_)
    report += ['','## Проверки','',
               'Ошибку считаем только после известного отрезка. Все пять вариантов получают одну и ту же предысторию. Для Deep OKHS каждую MSE сверяем с массивом прогнозов. У базовых методов сохраняем ширину ядра, выбранную на исходной валидации. Для OKHS также сверяем ранг.',
               '', 'В forecasts.png показана первая координата первой тестовой траектории запуска 41. Вертикальная линия отмечает начало прогноза. В validation.png и validation.csv можно проследить ход настройки, в matched.csv — сравнить отдельные запуски.']
    (final/'REPORT.md').write_text('\n'.join(report)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'calibration')
    torch.set_num_threads(1)
    with torch.no_grad():
        build(p.parse_args().root)
