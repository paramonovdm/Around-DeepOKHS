"""Aggregate normalized risks per model; count individual hits and difficult starts."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from report import NAMES
from utility_trial import ROOT, CASES, RUNS, METHODS

LABEL = dict(principal='Главная пара',fixed='Общая пара по CV',cheap='Быстрый выбор по снимкам',
             modal='Полная модальная опора',selected='Прежний индивидуальный',energy='Энергия без штрафа',
             discount='Энергия со штрафом',tuned_energy='Энергия с подбором штрафа',
             pair_energy='Энергия выхода пары',independent='Без перекрёстных членов',
             utility='Оценка снижения MSE',penalized='Оценка со штрафом',
             cubic='Кубическая опора',oracle='Минимум среди пар')
SHOW = ('fixed','modal','selected','discount','utility','oracle')


def collect(folder):
    with (folder/'scores.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['candidates'])>1]
    out = []
    for r in rows:
        with np.load(folder/r['case']/(r['seed']+'.npz')) as data:
            loss = data['mse']
            idx = np.arange(len(loss))
            base = loss[idx,data['fixed']]
            best = loss.min(1)
            hard = base>1.1*best
            for name in METHODS:
                chosen = loss[idx,data[name]]
                np.testing.assert_allclose(chosen.mean(),float(r[name]),atol=0.,rtol=1e-10)
                out.append(dict(case=r['case'],seed=r['seed'],method=name,n=len(idx),
                                relative=chosen.mean()/base.mean(),exact=(chosen==best).sum(),
                                hit=(chosen<=1.1*best).sum(),hard=hard.sum(),
                                hard_hit=((chosen<=1.1*best)&hard).sum(),
                                worse=(chosen>1.1*base).sum()))
    return out


def aggregate(rows,method,case=None):
    selected = [r for r in rows if r['method']==method and (case is None or r['case']==case)]
    result = {k:sum(r[k] for r in selected) for k in ('n','exact','hit','hard','hard_hit','worse')}
    result['relative'] = np.mean([r['relative'] for r in selected])
    return result


def plot(root,rows):
    fig,axes = plt.subplots(1,2,figsize=(12.8,5.8),gridspec_kw={'width_ratios':[1.28,1]})
    fig.subplots_adjust(left=.172,right=.956,top=.76,bottom=.225,wspace=.53)
    fig.text(.03,.915,'Какие пары дают более точный прогноз из одного старта',fontsize=18,
             weight='bold',color='#17324b')
    fig.text(.03,.847,'Две новые серии  •  38 912 прогнозов с выбором пары  •  2 470 трудных случаев',fontsize=12)
    a,b = axes
    names = list(CASES)
    y = np.arange(len(names))
    a.set_title('Снижение MSE к общей паре, %',fontsize=12,weight='bold',pad=15)
    a.axvline(0,color='#9097a6',lw=1)
    colors = {'selected':'#43649b','utility':'#008372','oracle':'#8b8d94','modal':'#7895b6','discount':'#bb6233'}
    for j,key in enumerate(('selected','utility','oracle')):
        gain = [100*(1-aggregate(rows,key,c)['relative']) for c in names]
        a.scatter(gain,y+(j-1)*.19,c=colors[key],s=42,marker=['s','o','x'][j],label=LABEL[key],zorder=3)
    a.set_yticks(y,[NAMES[c] for c in names])
    a.set_xlim(-2,44)
    a.set_ylim(6.55,-.55)
    a.legend(loc='upper center',bbox_to_anchor=(.55,-.125),frameon=False,ncol=2,fontsize=9)
    b.set_title('Успех на трудных стартах, %',fontsize=12,weight='bold',pad=15)
    for j,key in enumerate(('utility','selected','modal','discount')):
        r = aggregate(rows,key)
        pct = 100*r['hard_hit']/r['hard']
        b.barh(j,pct,color=colors[key],height=.51)
        b.text(pct+1.3,j,f'{pct:.1f}',va='center',fontsize=11,weight='bold')
    b.set_xlim(0,114)
    b.set_ylim(3.6,-.6)
    b.set_yticks(range(4),['Новый критерий','Прежний личный','Все моды как опора','Энергия со штрафом'])
    b.set_xticks([0,25,50,75,100])
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.2)
        ax.tick_params(length=0,pad=7)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(.03,.03,'Успех означает ошибку не выше 110% от минимума среди пар. На трудных стартах общая пара превышает этот порог.',fontsize=10)
    fig.savefig(root/'comparison.png',dpi=155)
    plt.close(fig)


def report(root):
    series = {s:collect(root/s) for s in RUNS}
    pooled = series['new']+series['new_repeat']
    plot(root,pooled)
    lines = ['# Выбор двух мод на семи системах','',
             'R — среднее отношений MSE к MSE общей пары по сравнимым моделям. Меньше лучше. '
             'Трудные старты определяются по проигрышу общей пары более чем на 10% личному минимуму. '
             'Две модели с единственной парой исключены из сводок, их MSE остаются в исходных CSV.','']
    for title,rows in [('Две новые серии вместе',pooled),*series.items()]:
        ref = aggregate(rows,'fixed')
        lines += ['## '+title,'',f'Сравнимых прогнозов — {ref["n"]}. Трудных — {ref["hard"]}.','',
                  '| Способ выбора | R | Точно | В пределах 10% | Из них на трудных | Хуже общей более чем на 10% |',
                  '|---|---:|---:|---:|---:|---:|']
        for name in METHODS:
            r = aggregate(rows,name)
            lines.append(f'| {LABEL[name]} | {r["relative"]:.6g} | {r["exact"]} | {r["hit"]} | {r["hard_hit"]} | {r["worse"]} |')
        lines += ['', 'R по каждой системе, нормировка внутри каждой модели.', '',
                  '| Система | '+' | '.join(LABEL[k] for k in SHOW)+' |',
                  '|---|'+'---:|'*len(SHOW)]
        for c in CASES:
            lines.append('| '+NAMES[c]+' | '+' | '.join(f'{aggregate(rows,k,c)["relative"]:.6f}' for k in SHOW)+' |')
        lines.append('')
    (root/'TABLES.md').write_text('\n'.join(lines)+'\n')
    with (root/'summary.csv').open('w') as f:
        first = True
        for s,rows in series.items():
            for r in rows:
                if first:
                    writer = csv.DictWriter(f,fieldnames=['series',*r])
                    writer.writeheader()
                    first = False
                writer.writerow(dict(series=s,**r))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'utility')
    report(p.parse_args().root)
