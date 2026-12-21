"""Aggregate within-seed choices before comparing across seeds."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from modal_pool import ROOT, ADDED, POOL
from report import NAMES

LABELS = {**NAMES,'heat5':'Диффузия, 5 узлов','damped_pair':'Затухающий осциллятор + релаксации',
          'cubic_sensor':'Кубическое смешивание','balanced_energy':'Сбалансированное возбуждение','fast_energy':'Сильно возбуждённые быстрые моды'}


def summarize(folder):
    with (folder/'subspaces.csv').open() as f:
        entries = list(csv.DictReader(f))
    groups = {}
    for row in entries:
        groups.setdefault((row['case'],int(row['seed'])),[]).append(row)
    details = []
    for (case,seed),group in groups.items():
        main = max(group,key=lambda r:float(r['trace']))
        others = [r for r in group if r is not main]
        for metric in ['rec','late_rec','pred']:
            def test(r):
                return float(r['test_'+metric])
            selected = min(group,key=lambda r:float(r['val_'+metric]))
            median = np.median([test(r) for r in others]) if others else np.nan
            details.append(dict(case=case,seed=seed,metric=metric,count=len(group),
                                principal=main['pair'],chosen=selected['pair'],score=test(main),
                                val_chosen_test=test(selected),other_median=median,
                                ratio=test(main)/median,rank=1+sum(test(r)<test(main) for r in others)))
    with (folder/'paired.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    report = ['# Как главная по спектру пара прогнозирует движение и восстанавливает состояние','',
              'В каждом запуске делим средний квадрат ошибки (MSE) главной пары на медиану ошибок остальных пар. Таблица показывает медиану этих отношений R. При R < 1 главная пара точнее типичной альтернативы, но другая пара всё ещё может оказаться лучше. Столбец с числом первых мест показывает, как часто главная пара обошла всех на тесте. Для применения пару выбираем заранее по валидации.','',
              '| Система | Пригодные повторы | R восстановления t=0 | R восстановления поздних снимков | R прогноза | Главная пара первая в прогнозе | MSE главной / MSE пары по валидации, прогноз |',
              '|---|---:|---:|---:|---:|---:|---:|']
    fig,axes = plt.subplots(1,2,figsize=(12,6.5),layout='constrained',sharey=True)
    summary = []
    cases = [c for c in POOL if any(r['case']==c for r in details)]
    for i,c in enumerate(cases):
        rows = [r for r in details if r['case']==c and r['count']>1]
        grouped = {m:[r for r in rows if r['metric']==m] for m in ['rec','late_rec','pred']}
        if not rows:
            report.append(f'| {LABELS[c]} | 0 | — | — | — | — | — |')
            continue
        ratios = {}
        for metric,g in grouped.items():
            a = np.array([r['ratio'] for r in g])
            ratios[metric]=np.median(a)
            draws=np.random.default_rng(950).choice(a,size=(10000,len(a)))
            low,high=np.quantile(np.median(draws,axis=1),[.025,.975])
            summary.append(dict(case=c,metric=metric,eligible=len(a),ratio=np.median(a),
                                lower=low,upper=high,principal_mse=np.median([r['score'] for r in g]),
                                chosen_mse=np.median([r['val_chosen_test'] for r in g]),
                                first=sum(r['rank']==1 for r in g)))
            if metric in ['rec','pred']:
                ax = axes[int(metric=='pred')]
                ax.scatter(a, np.full(len(a),i),alpha=.3,s=14)
                ax.scatter(np.median(a),i,marker='D',s=35,color='black')
        g=grouped['pred']
        wins=sum(r['rank']==1 for r in g)
        vs_val=np.median([r['score']/r['val_chosen_test'] for r in g])
        total=sum(r['metric']=='pred' and r['case']==c for r in details)
        report.append(f"| {LABELS[c]} | {len(g)}/{total} | {ratios['rec']:.4g} | {ratios['late_rec']:.4g} | {ratios['pred']:.4g} | {wins}/{len(g)} | {vs_val:.4g} |")
    for ax,title in zip(axes,['Восстановление начального состояния','Прогноз на дальнем горизонте']):
        ax.set_xscale('log')
        ax.axvline(1,color='grey',ls='--')
        ax.set_title(title)
        ax.set_xlabel('Отношение MSE главной пары к медиане альтернатив')
    axes[0].set_yticks(range(len(cases)),[LABELS[c] for c in cases])
    axes[0].invert_yaxis()
    fig.savefig(folder/'ratios.png',dpi=150)
    plt.close(fig)
    with (folder/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    report += ['','В пяти контрольных системах точно известно, как меняются моды. Поэтому восстановление по снимку в поздний момент и прогноз из начальных амплитуд совпадают. Программа проверяет это равенство. В системах диплома оно может нарушаться. Для каждой пары учим своё линейное считывание на одних и тех же тренировочных снимках. Тестовое будущее при этом скрыто.',
               '','Если допустима только одна пара, сравнить её не с чем. Такие запуски сохранены в данных и пропущены в таблице. У обученных матриц допускаются собственные числа с положительной вещественной частью. Поэтому спектральное правило иногда выбирает растущий прогноз. В summary.csv приведены абсолютные MSE и парные бутстреп-интервалы медиан. При трёх повторах эти интервалы дают лишь ориентир.',
               '','Для повторения из корня проекта запустите `.venv/bin/python src/modal_pool.py --output results/modal-repeat`, затем `.venv/bin/python src/modal_pool_report.py --folder results/modal-repeat`. Отдельные системы выбираются через `--systems`.']
    (folder/'REPORT.md').write_text('\n'.join(report)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'results'/'modal-pool')
    summarize(p.parse_args().folder)
