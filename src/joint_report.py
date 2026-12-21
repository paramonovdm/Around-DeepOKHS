"""Verify saved paired MSEs, then build tables and figures for the joint trial."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from calibrate import CASES, SEEDS, ROOT
from joint_trial import VARIANTS
from report import NAMES

SPLITS = {'fresh': 'Основной тест · 256', 'original': 'Прежний тест · 128',
          'common': 'Общие начальные условия · 1024'}
METHODS = ('baseline', *VARIANTS)
COLORS = ['#167765', '#3358a0', '#bf4e24']


def read_scores(root):
    with (root/'scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    data = {(r['case'],int(r['seed']),r['split'],r['method']): float(r['mse']) for r in rows}
    assert len(data) == len(rows) == len(CASES)*len(SEEDS)*len(METHODS)*len(SPLITS)
    for case in CASES:
        for seed in SEEDS:
            for split in SPLITS:
                with np.load(root/case/str(seed)/f'{split}.npz') as d:
                    if split == 'common':
                        if seed == SEEDS[0]:
                            starts = d['x0']
                        np.testing.assert_array_equal(d['x0'], starts)
                        assert len(starts) == 1024
                    else:
                        mask = ~d['prefix']
                        truth = d['truth'][:,mask]
                        assert len(truth) == (256 if split == 'fresh' else 128)
                    for method in METHODS:
                        err = d[method] if split == 'common' else (d[method][:,mask]-truth)**2
                        assert np.isfinite(err).all()
                        np.testing.assert_allclose(err.mean(), data[case,seed,split,method],
                                                   atol=0, rtol=1e-11)
    return {(split,m):np.array([[data[c,s,split,m] for s in SEEDS] for c in CASES])
            for split in SPLITS for m in METHODS}


def delta(r):
    return '0,0%' if abs(r-1)<1e-7 else f'{100*(r-1):+.1f}%'.replace('.',',')


def tables(root, data):
    out = ['# Контрольные таблицы', '', 'MSE будущего, медиана трёх моделей. '
           'В последнем столбце приведено изменение отношения медиан относительно единицы. '
           'Для линейного примера даны только абсолютные значения.', '']
    for split, title in SPLITS.items():
        out += ['## '+title, '', '| Система | '+' | '.join(METHODS)+' | Δ joint к baseline |',
                '|---|'+'---:|'*(len(METHODS)+1)]
        for i,c in enumerate(CASES):
            med = {m:np.median(data[split,m][i]) for m in METHODS}
            diff = delta(med['joint']/med['baseline']) if i else '—'
            out.append('| '+NAMES[c]+' | '+' | '.join(f'{med[m]:.5g}' for m in METHODS)+f' | {diff} |')
        out += ['', 'Сравнение для одной и той же исходной модели. Изменения меньше 10⁻⁷ '
                'по модулю в относительных единицах считаем совпадением.', '',
                '| Метод | Лучше | Совпало | Хуже | Медианное изменение MSE | Без линейной |',
                '|---|---:|---:|---:|---:|---:|']
        for m in VARIANTS:
            ratio = data[split,m]/data[split,'baseline']
            better, worse = (ratio < 1-1e-7).sum(), (ratio > 1+1e-7).sum()
            out.append(f'| {m} | {better} | {ratio.size-better-worse} | {worse} | '
                       f'{delta(np.median(ratio))} | {delta(np.median(ratio[1:]))} |')
        out += ['']
    out += ['## Отдельные модели на общих начальных условиях', '',
            'Доля улучшений считается по 1024 траекториям каждой системы. В последнем столбце '
            'дана доля суммарной исходной ошибки, которую добавляют десять траекторий '
            'с наибольшим ростом MSE. Отрицательное число означает уменьшение.', '',
            '| Система | Seed | Δ MSE | Улучшено | Без изменений | Вклад 10 траекторий |',
            '|---|---:|---:|---:|---:|---:|']
    for case in CASES:
        for seed in SEEDS:
            with np.load(root/case/str(seed)/'common.npz') as f:
                a,b = f['baseline'], f['joint']
            excess = np.sort(b-a)[-10:].sum()/a.sum()
            out.append(f'| {NAMES[case]} | {seed} | {delta(b.mean()/a.mean())} | '
                       f'{(b<a*(1-1e-7)).mean():.1%} | {(np.abs(b/a-1)<=1e-7).mean():.1%} | '
                       f'{excess:+.1%} |')
    (root/'TABLES.md').write_text('\n'.join(out)+'\n')


def figures(root, data):
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.spines.left':False, 'text.color':'#182d45',
                         'axes.labelcolor':'#182d45','axes.titleweight':'bold'})
    fig, axes = plt.subplots(1,2,figsize=(12.3,5.6),sharey=True)
    y = np.arange(6)
    fig.subplots_adjust(left=.19,right=.97,top=.755,bottom=.22,wspace=.13)
    fig.text(.035,.92,'Как меняется ошибка прогноза после совместной донастройки',fontsize=18,weight='bold')
    fig.text(.035,.855,'Изменение MSE относительно полной калибровки, %     •     Левее нуля — точнее',fontsize=12)
    for ax in axes:
        ax.axvline(0,color='#7a8492',lw=1.3)
        ax.grid(axis='x',alpha=.18)
        ax.set_xlim(-101,96)
        ax.set_xticks([-100,-75,-50,-25,0,25,50,75])
        ax.tick_params(axis='both',length=0,pad=8)
        ax.set_ylim(5.55,-.55)
    axes[0].set_yticks(y,[NAMES[c] for c in list(CASES)[1:]])
    axes[0].set_title('Изменение медианы трёх MSE',pad=13)
    axes[1].set_title('Каждая модель на основном тесте',pad=13)
    for i,(split,label) in enumerate(SPLITS.items()):
        change = 100*(np.median(data[split,'joint'][1:],axis=1)/
                      np.median(data[split,'baseline'][1:],axis=1)-1)
        axes[0].barh(y+(i-1)*.24,change,height=.18,color=COLORS[i],label=label)
        axes[0].scatter(change,y+(i-1)*.24,s=15,color=COLORS[i])
    ratios = 100*(data['fresh','joint'][1:]/data['fresh','baseline'][1:]-1)
    for i,seed in enumerate(SEEDS):
        axes[1].scatter(ratios[:,i],y+(i-1)*.15,color=COLORS[i],marker=['o','s','^'][i],
                        label=f'Seed {seed}',s=52,zorder=4)
    axes[0].legend(loc='upper center',bbox_to_anchor=(.45,-.13),fontsize=9,frameon=False,ncol=2)
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=10,frameon=False,ncol=3)
    fig.text(.035,.022,'Линейная система опущена. Уже у исходной модели медианная MSE ниже 10⁻¹⁰.',fontsize=10)
    fig.savefig(root/'changes.png',dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2,4,figsize=(13,6.4))
    fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.14,wspace=.32,hspace=.49)
    fig.text(.035,.91,'Как валидация выбирает момент остановки',fontsize=18,weight='bold')
    fig.text(.035,.854,'Ошибка на 16 отложенных траекториях относительно старта. Точка отмечает сохранённые веса.',fontsize=12)
    for ax,case in zip(axes.flat,CASES):
        for i,seed in enumerate(SEEDS):
            h = np.genfromtxt(root/case/str(seed)/'joint'/'history.csv',delimiter=',',names=True)
            v = h['validation_mse']/h['validation_mse'][0]
            idx = np.argmin(v)
            ax.plot(h['iteration'],v,lw=2,color=COLORS[i],label=f'Seed {seed}')
            ax.scatter(h['iteration'][idx],v[idx],color=COLORS[i],s=45,zorder=5,edgecolor='white')
        ax.set_title(NAMES[case],fontsize=12)
        if case == 'linear':
            ax.set_yscale('log')
        ax.set_xticks([0,20,40,60,80])
        ax.axhline(1.,ls='--',color='#44536a',alpha=.6,lw=1)
        ax.grid(axis='y',alpha=.18)
        if case!='linear':
            from matplotlib.ticker import MaxNLocator, NullLocator, ScalarFormatter
            ax.set_yscale('linear')
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(ScalarFormatter())
    axes.flat[-1].axis('off')
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(),loc='center',frameon=False)
    fig.text(.035,.035,'По горизонтали — бюджет итераций L-BFGS. 1 соответствует исходной калибровке. Для линейной системы шкала логарифмическая.',fontsize=10)
    fig.savefig(root/'training.png',dpi=150)
    plt.close(fig)



def pendulum(root):
    from matplotlib.colors import TwoSlopeNorm
    fig, axes = plt.subplots(1,3,figsize=(12.6,5.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.97,top=.72,bottom=.31,wspace=.14)
    fig.text(.04,.91,'Маятник • где меняется точность прогноза',fontsize=18,weight='bold')
    fig.text(.04,.835,'Одинаковые 1024 старта для трёх моделей. Обведены 10 наибольших приростов ошибки в абсолютных единицах.',fontsize=11)
    for ax,seed in zip(axes, SEEDS):
        with np.load(root/'pendulum'/str(seed)/'common.npz') as f:
            x,v = f['x0'].T
            b,j = f['baseline'], f['joint']
        idx = np.argsort(j-b)[-10:]
        points = ax.scatter(x,v,c=np.log2(j/b),s=12,cmap='RdBu_r',norm=TwoSlopeNorm(0,-2,2),linewidths=0)
        ax.scatter(x[idx],v[idx],s=52,facecolors='none',edgecolors='#191b2d',lw=.95)
        ax.set_title(f'Seed {seed}   ·   MSE {delta(j.mean()/b.mean())}',fontsize=12,pad=10)
        ax.set_xlabel('Начальный угол')
        ax.set_xticks([-2,-1,0,1,2])
        ax.set_yticks([-1,-.5,0,.5,1])
    axes[0].set_ylabel('Начальная скорость')
    cb = fig.colorbar(points,cax=fig.add_axes([.25,.122,.5,.032]),orientation='horizontal',extend='both')
    cb.set_ticks([-2,-1,0,1,2],labels=['¼','½','1','2','4'])
    cb.set_label('Отношение MSE после донастройки к исходной MSE')
    fig.savefig(root/'pendulum.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'results'/'joint')
    root = parser.parse_args().root
    scores = read_scores(root)
    tables(root,scores)
    figures(root,scores)
    pendulum(root)
