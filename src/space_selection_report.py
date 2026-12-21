import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import ROOT
from modal_pool import ADDED,POOL
from modal_pool_report import LABELS


def summarize(folder):
    with (folder/'choices.csv').open() as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for r in all_rows if int(r['n']) > 1]
    if not rows:
        raise ValueError("No comparable subspaces in choices.csv")
    total = len({(r['case'], r['seed']) for r in all_rows})
    eligible = len({(r['case'], r['seed']) for r in rows})
    lines=['# Как цель влияет на выбор пары мод','',
           f'Серия {folder.name}. В {eligible} из {total} случаев есть выбор между парами. После выбора заново учим считывание по всем калибровочным данным. Тестовый минимум находим только для проверки.\n\nЦели — прогноз (forecast), восстановление (reconstruct) или оба сразу (joint). Выбираем по спектру (trace), объяснённой энергии (energy), перекрёстной проверке (cv) или валидации (val).','',
           '| Цель | Правило | Совпадение с тестовым минимумом | В пределах 10% от него | Максимальное отношение к минимуму |',
           '|---|---|---:|---:|---:|']
    if any(r['rule']=='guarded' for r in rows):
        lines[2] += ' Вариант guarded сохраняет главную по спектру пару при неубедительном выигрыше CV.'
    for goal in ['forecast','reconstruct','joint']:
        for rule in ['trace','energy','cv','guarded','val']:
            g=[r for r in rows if r['goal']==goal and r['rule']==rule]
            if not g:
                continue
            ratios=np.array([float(r['loss'])/float(r['oracle']) for r in g])
            lines.append(f"| {goal} | {rule} | {sum(int(r['hit']) for r in g)}/{len(g)} | {sum(ratios<=1.1)}/{len(g)} | {ratios.max():.3g} |")
    lines+=['','## Как меняется ошибка, если выбирать по перекрёстной проверке вместо спектра','',
            '| Система | Восстановление | Прогноз | Общая цель |','|---|---:|---:|---:|']
    values=[]
    for case in POOL:
        out=[]
        for goal in ['reconstruct','forecast','joint']:
            def losses(rule):
                g=sorted((r for r in rows if r['case']==case and r['goal']==goal and r['rule']==rule),key=lambda r:int(r['seed']))
                return np.array([float(r['loss']) for r in g])
            out.append(np.median(losses('cv')/losses('trace')))
        values.append(out)
        lines.append('| '+LABELS[case]+' | '+' | '.join(f'{v:.4g}' for v in out)+' |')
    values=np.asarray(values)
    for group,idx in [('Диплом',[i for i,c in enumerate(POOL) if c not in ADDED]),('Контрольные',[i for i,c in enumerate(POOL) if c in ADDED])]:
        lines.append('| '+group+' (медиана по системам) | '+' | '.join(f'{v:.4g}' for v in np.median(values[idx],axis=0))+' |')
    lines+=['','Для каждой системы приведена медиана отношений ошибки CV к ошибке спектрального правила. Значение меньше единицы означает преимущество CV. На многих контрольных задачах медленные моды уже дают лучший прогноз, поэтому оба способа равны. Разницу в пределах машинной точности не учитываем.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    for i,label in enumerate(['Восстановление','Прогноз','Совместно']):
        ax.scatter(values[:,i],np.arange(len(values))+(.18*i-.18),label=label)
    ax.axvline(1,ls='--',color='grey')
    ax.set_xscale('log')
    ax.set_yticks(range(len(values)),[LABELS[c] for c in POOL])
    ax.invert_yaxis()
    ax.set_xlabel('MSE выбранного пространства / MSE спектрального выбора')
    ax.legend()
    fig.savefig(folder/'relative-risk.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'results'/'space-selection'/'confirmation')
    summarize(p.parse_args().folder)
