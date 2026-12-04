"""Regenerate the report tables and figures from per-trajectory losses."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from modal_pool import ADDED, POOL
from report import NAMES

LABEL = dict(NAMES, heat5='Тепловая система', damped_pair='Затухающий осциллятор',
             cubic_sensor='Кубический датчик', fast_energy='Сильные быстрые моды',
             balanced_energy='Равные амплитуды')


def loss_ratio(loss, reference):
    """Identical exact forecasts have ratio one; positive loss over zero is infinite."""
    loss, reference = np.broadcast_arrays(loss, reference)
    result = np.where(loss == 0, 1., np.inf)
    return np.divide(loss, reference, out=result, where=reference != 0)


def read_series(folder):
    with (folder/'scores.csv').open() as source:
        records = [r for r in csv.DictReader(source) if int(r['candidates']) > 1]
    summaries, detail = {}, {}
    for case in POOL:
        group = [r for r in records if r['case'] == case]
        if not group:
            raise ValueError(f'{folder}: no comparable forecasts for {case}')
        samples = []
        normalized = []
        for r in group:
            path = folder/case/(r['seed']+'.npz')
            with np.load(path) as data:
                mse = data['mse']
                if (mse.ndim != 2 or 0 in mse.shape or mse.shape[1] != int(r['candidates'])
                        or not np.isfinite(mse).all() or np.any(mse < 0)):
                    raise ValueError(f'{path}: invalid candidate losses')
                row = np.arange(len(mse))
                losses = {}
                for name in ('fixed', 'selected', 'modal', 'oracle'):
                    ids = data[name]
                    if (ids.shape != row.shape or not np.issubdtype(ids.dtype, np.integer)
                            or np.any(ids < 0) or np.any(ids >= mse.shape[1])):
                        raise ValueError(f'{path}: invalid {name} selections')
                    losses[name] = mse[row, ids]
                losses['full'] = data['full']
                if not np.array_equal(losses['oracle'], mse.min(axis=1)):
                    raise ValueError(f'{path}: oracle differs from per-trajectory minimum')
                for name, values in losses.items():
                    if (values.shape != row.shape or not np.isfinite(values).all() or np.any(values < 0)
                            or not np.isclose(values.mean(), float(r[name]), rtol=1e-9, atol=0.)):
                        raise ValueError(f'{path}: inconsistent {name} scores')
                e, o, b = [losses[k] for k in ('selected', 'oracle', 'fixed')]
                samples.append(np.column_stack((loss_ratio(e,o), loss_ratio(b,o), loss_ratio(e,b),
                                                 e == o, loss_ratio(losses['modal'],o))))
                normalized.append([loss_ratio(losses[k].mean(), b.mean())
                                   for k in ('modal','selected','oracle','full')])
        detail[case] = np.vstack(samples)
        summaries[case] = dict(zip(('modal','selected','oracle','full'), np.mean(normalized, axis=0)))
    return summaries, detail


def tables(folder):
    report = ['# Результаты на новых начальных состояниях', '']
    for run in ('confirmation','repeat'):
        summaries, detail = read_series(folder/run)
        report += ['## ' + ('Основная проверка' if run=='confirmation' else 'Независимый повтор'), '',
                   'B — MSE общей пары. В таблице сначала делим среднюю MSE каждого метода на B той же модели, затем усредняем отношения внутри системы. '
                   'Столбец «В пределах 10%» рассчитан по каждой траектории отдельно.', '',
                   '| Система | Индивидуальный метод / B | Первая версия / B | Личный минимум / B | Полный словарь / B | В пределах 10% |',
                   '|---|---:|---:|---:|---:|---:|']
        substantial = passed = 0
        for case, result in summaries.items():
            s, m, o, f = [result[k] for k in ('selected','modal','oracle','full')]
            substantial += 1-o >= .02
            passed += 1-o >= .02 and 1-s >= .5*(1-o)
            near = np.mean(detail[case][:,0] <= 1.1)
            report.append(f'| {LABEL[case]} | {s:.4f} | {m:.4f} | {o:.4f} | {f:.4f} | {near:.2%} |')
        report += ['', f'Хотя бы половина доступного выигрыша получена у {passed} из {substantial} систем с потенциалом от 2%.', '',
                   '| Группа | Траекторий | Выбрана лучшая пара | В пределах 10% | Общая пара в пределах 10% | В пределах 10% среди трудных случаев | Хуже общей пары более чем на 10% | Максимум MSE / личный минимум |',
                   '|---|---:|---:|---:|---:|---:|---:|---:|']
        for added in (False,True):
            v = np.vstack([a for c,a in detail.items() if (c in ADDED)==added])
            hard = v[:,1]>1.1
            report.append(f'| {"Контроли" if added else "Системы диплома"} | {len(v)} | {int(v[:,3].sum())} | {sum(v[:,0]<=1.1)} | {sum(~hard)} | {sum(v[hard,0]<=1.1)}/{sum(hard)} | {sum(v[:,2]>1.1)} | {v[:,0].max():.2f} |')
        report += ['', 'Трудные случаи — траектории, где MSE общей пары превышала личный минимум больше чем на 10%.', '']
    (folder/'TABLES.md').write_text('\n'.join(report)+'\n')


def figures(folder):
    fig, ax = plt.subplots(figsize=(9.6,6.5), layout='constrained')
    for shift, run, color, label in [(-.15,'confirmation','#087565','Основная серия'),
                                      (.15,'repeat','#8155a0','Независимый повтор')]:
        results, _ = read_series(folder/run)
        for i,(case,r) in enumerate(results.items()):
            x,y = 100*(1-r['selected']),100*(1-r['oracle'])
            ax.plot([x,y], [i+shift]*2, color=color, lw=1.4, alpha=.7)
            ax.scatter(y,i+shift,s=52, facecolor='white', edgecolor=color)
            ax.scatter(x,i+shift,s=21,color=color,label=label if not i else None)
    ax.set_yticks(range(len(results)),[LABEL[c] for c in results])
    ax.invert_yaxis()
    ax.set_xlabel('Снижение MSE относительно общей пары, %')
    ax.set_title('Индивидуальный выбор и предел при известном будущем', loc='left')
    ax.grid(axis='x',alpha=.2)
    ax.legend(title='Точка — фактический выигрыш, кольцо — доступный предел',
              loc='upper center',bbox_to_anchor=(.5,-.1),frameon=False,ncol=2)
    fig.savefig(folder/'gain.png',dpi=150)
    plt.close(fig)
    case_dir = folder/'confirmation'/'stuart_landau'
    with np.load(case_dir/'53.npz') as data, np.load(case_dir/'examples.npz') as series:
        fixed, chosen = data['fixed'],data['selected']
        indices = [group[0] for group in (np.flatnonzero(chosen==fixed), np.flatnonzero(chosen!=fixed))
                   if len(group)]
        fig, axes = plt.subplots(1,len(indices),figsize=(5.25*len(indices),4),layout='constrained')
        axes = np.atleast_1d(axes)
        for ax,i in zip(axes,indices):
            for name,label,style,color in [('observed','Истинная траектория','-','#25282d'),
                           ('fixed','Общая пара','--','#cc7b32'),('selected','Индивидуальная пара',':','#087565')]:
                ax.plot(series['times'],series[name][i,:,0],style,color=color,lw=2,label=label)
            x0 = ', '.join(f'{x:.2f}' for x in data['initial'][i])
            ax.set_title(f'Начальное состояние ({x0})',fontsize=11)
            ax.set(xlabel='Время',ylabel='Первая координата')
            ax.grid(alpha=.18)
        axes[0].legend(fontsize=8)
        fig.suptitle('Стюарт–Ландау · прогноз из известного начального состояния')
        fig.savefig(folder/'two-forecasts.png',dpi=150)
        plt.close(fig)


def hard_cases(folder):
    series = [read_series(folder/run)[1] for run in ('confirmation','repeat')]
    fig, axes = plt.subplots(1, 2, figsize=(10.4,4.2), layout='constrained', sharey=True)
    for ax, controls in zip(axes, (False,True)):
        for i, detail in enumerate(series):
            rows = np.vstack([v for case,v in detail.items() if (case in ADDED) == controls])
            hard = rows[rows[:,1] > 1.1]
            for j,(col,color,label) in enumerate(((4,'#4c6586','Полный словарь как опора'),
                                                   (0,'#097561','Опора по валидации'))):
                count = np.count_nonzero(hard[:,col] <= 1.1)
                rate = 100*count/len(hard) if len(hard) else 0
                x = i + (j-.5)*.36
                ax.bar(x,rate,width=.32,color=color,label=label if i==0 else None)
                ax.text(x,rate+1.5,f'{count}/{len(hard)}' if len(hard) else 'нет случаев',
                        ha='center',fontsize=9)
        ax.set_xticks([0,1],['Основная серия','Повтор'])
        ax.set_title('Контрольные системы' if controls else 'Системы диплома')
        ax.set_ylim(0,111)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Прогнозы в пределах 10% от личного минимума, %')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Траектории, где ошибка общей пары выше личного минимума более чем на 10%')
    fig.savefig(folder/'hard-cases.png',dpi=160)
    plt.close(fig)


def mode_switches(folder):
    with np.load(folder/'confirmation'/'logistic'/'53.npz') as data:
        order = np.argsort(data['initial'][:,0])
        x = data['initial'][order,0]
        mse = data['mse'][order]
        selected = data['selected'][order]
        oracle = data['oracle'][order]
        fig, (ax, rows) = plt.subplots(2,1,figsize=(9.5,5.8),sharex=True,
                                      height_ratios=[3,1],layout='constrained')
        for i,pair in enumerate(data['pair_ids']):
            eig = data['eig'][pair[0]]
            if pair[1] == -1:
                label = f'{eig.real:.3f} ± {abs(eig.imag):.3f}i'
            else:
                label = f'{eig.real:.3f} и {data["eig"][pair[1]].real:.5f}'
            line, = ax.plot(x,mse[:,i],lw=1.6,label=label.replace('.',','))
            for y,ids in enumerate((oracle,selected)):
                rows.scatter(x[ids==i],np.full(np.sum(ids==i),y),color=line.get_color(),marker='|',s=65)
        rows.set_yticks([0,1],['Лучшее по тесту','Выбрано по x₀'])
        rows.set_ylim(-.55,1.55)
        rows.set_xlabel('Начальное состояние x₀')
        ax.set_yscale('log')
        ax.set_ylabel('MSE дальнего прогноза')
        ax.legend(title='Собственные числа пары',ncol=3,fontsize=9)
        ax.grid(axis='y',alpha=.16)
        ax.set_title('Логистическая система · ошибки всех пар на новых траекториях')
        fig.savefig(folder/'mode-switches.png',dpi=160)
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    tables(args.folder)
    figures(args.folder)
    hard_cases(args.folder)
    mode_switches(args.folder)
