"""Regenerate the rank comparison, using paired data for every ratio."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from calibrate import CASES,SEEDS,ROOT
from report import NAMES


def report(root):
    with (root/'scores.csv').open() as f:
        data = {(r['split'],r['case'],int(r['seed']),r['method']):float(r['mse'])
                for r in csv.DictReader(f)}
    lines = ['# Сравнение прогнозов', '', 'В таблицах по системам указана медиана MSE. '
             'В попарных сравнениях сначала делим MSE моделей с одинаковым seed. '
             'Для четырёх координат берём только исходные модели ранга выше четырёх.', '']
    methods = ('baseline','full','start2','maps2','dynamics2','space2','joint2','start4','joint4',
               'individual','start_x0','direct2')
    def values(split,method):
        return np.array([[data.get((split,c,s,method),np.nan) for s in SEEDS] for c in CASES])
    for split,title in [('new','512 новых стартов'),('previous','256 прежних стартов')]:
        lines += ['## '+title,'']
        for keys in [methods[:7],methods[9:],('joint2','joint4','full')]:
            restricted = 'joint4' in keys
            lines += ['| Система | n | '+' | '.join(keys)+' |','|---|---:|'+'---:|'*len(keys)]
            for i,c in enumerate(CASES):
                keep = np.isfinite(values(split,keys[1])[i])
                if not keep.any():
                    continue
                cells = [f'{np.median(values(split,k)[i,keep]):.5g}' for k in keys]
                lines.append(f'| {NAMES[c]} | {keep.sum()} | '+' | '.join(cells)+' |')
            lines.append('')
        lines += ['Только нелинейные системы. Отрицательное изменение означает улучшение.',
                  '', '| Модель | С чем сравниваем | Лучше | Медианное изменение |',
                  '|---|---|---:|---:|']
        for a,b in [('direct2','individual'),('joint2','start2'),('joint2','maps2'),
                    ('space2','dynamics2'),('joint2','dynamics2'),('joint2','space2'),
                    ('joint2','full'),('joint4','joint2'),('joint4','full')]:
            r = (values(split,a)/values(split,b))[1:]
            r = r[np.isfinite(r)]
            lines.append(f'| {a} | {b} | {(r<1-1e-6).sum()}/{len(r)} | {(np.median(r)-1):+.2%} |')
        lines.append('')
    (root/'TABLES.md').write_text('\n'.join(lines)+'\n')

    fig,axes = plt.subplots(1,2,figsize=(12.5,5.3),sharey=True)
    fig.subplots_adjust(top=.75,bottom=.22,left=.18,right=.97,wspace=.12)
    fig.text(.035,.91,'Сколько точности сохраняют две и четыре координаты',weight='bold',
             fontsize=18,color='#18324b')
    fig.text(.035,.838,'512 новых стартов на систему   •   Медиана парных отношений MSE   •   Меньше — лучше',fontsize=12)
    names = [NAMES[c] for c in list(CASES)[1:]]
    y = np.arange(len(names))
    for ax in axes:
        ax.set_xscale('log')
        ax.set_ylim(len(y)-.5,-.5)
        ax.set_yticks(y,names)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=11,which='both')
        ax.grid(axis='x',alpha=.25)
        ax.axvline(1,color='#495e70',lw=1.3)
        for spine in ax.spines.values():
            spine.set_visible(False)
    left,right = axes
    left.set_title('Только x₀  ·  за 1 принят прежний выбор пары',pad=14,weight='bold',fontsize=11)
    ratio = np.median((values('new','direct2')/values('new','individual'))[1:],axis=1)
    left.hlines(y,ratio,1,color='#9dcabe',lw=4)
    left.scatter(ratio,y,color='#007565',s=65,zorder=4)
    for yi,a in enumerate(ratio):
        left.text(a*.82,yi,f'−{100*(1-a):.1f}%',va='center',ha='right',fontsize=10,color='#00574d')
    left.set_xlim(.002,1.22)
    left.set_xticks([.003,.01,.03,.1,.3,1],['0,003','0,01','0,03','0,1','0,3','1'])
    right.set_title('С предысторией  ·  за 1 принята полная модель',pad=14,weight='bold',fontsize=11)
    eligible = np.isfinite(values('new','joint4')[1:])
    for m,color,dy,label in [('joint2','#b74d24',-.10,'2 координаты'),('joint4','#315ca5',.10,'4 координаты')]:
        r = (values('new',m)/values('new','full'))[1:]
        v = np.nanmedian(np.where(eligible,r,np.nan),axis=1)
        right.hlines(y+dy,1,v,color=color,alpha=.42,lw=2.8)
        right.scatter(v,y+dy,color=color,s=48,label=label,zorder=4)
    right.set_xlim(.85,700)
    right.set_xticks([1,3,10,30,100,300],['1','3','10','30','100','300'])
    right.legend(loc='upper center',bbox_to_anchor=(.49,-.115),frameon=False,ncol=2)
    fig.text(.035,.036,'Справа сравниваются 16 моделей, допускающих сжатие до четырёх координат. Линейная система приведена в таблицах.',fontsize=10)
    fig.savefig(root/'ranks.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT/'results'/'limited')
    report(p.parse_args().root)
