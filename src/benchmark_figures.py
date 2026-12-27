"""Build the eight benchmark figures directly from the archived measurements."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = '#182F47', '#465F73', '#DCE5EA'
OURS, OTHER, LIGHT, ACCENT = '#006B69', '#617D9A', '#439F99', '#B45317'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'text.color': INK, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.spines.bottom': False, 'axes.spines.left': False,
                     'xtick.major.size': 0, 'ytick.major.size': 0,
                     'legend.frameon': False, 'axes.axisbelow': True})


def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fmt(v, digits=2):
    return f'{v:,.{digits}f}'.replace(',', ' ').replace('.', ',')


def canvas(name, note, height=3.05):
    fig = plt.figure(figsize=(10.4, height), facecolor='white')
    fig.text(.025, 1-.12/height, name, fontsize=14, weight='bold', va='top')
    fig.text(.025, 1-.415/height, note, fontsize=10.7, va='top', color=MUTED)
    return fig


def save(fig, output, key):
    fig.savefig(output / (key + '.png'), dpi=145, facecolor='white')
    plt.close(fig)


def bars(out, key, name, note, rows, digits, upper):
    fig = canvas(name, note, 1.04+.40*len(rows))
    ax = fig.add_axes([.26, .075, .68, .925-.71/fig.get_figheight()])
    rows = sorted(rows, key=lambda r: r[1], reverse=upper)
    ax.set(xlim=(0, max(r[1] for r in rows)*1.19), ylim=(len(rows)-.5, -.5))
    ax.set_xticks([])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    for i, (label, val) in enumerate(rows):
        deep = label.startswith('Deep')
        color = (LIGHT if 'прямой' in label else OURS) if deep else OTHER
        ax.barh(i, val, color=color, height=.53)
        if deep:
            ax.get_yticklabels()[i].set(color=OURS, weight='bold')
        ax.annotate(fmt(val, digits), (val, i), (7, 0), textcoords='offset points',
                    va='center', color=OURS if deep else INK,
                    weight='bold' if deep else 'normal')
    save(fig, out, key)


def dojo(data, out):
    values = {(r['case'],r['seed'],r['method'],r['split']):float(r['benchmark_mse'])
              for r in data if r['h']=='39' and r['split'] in ('id','ood')
              and r['method'] in ('Deep','DMD')}
    assert len(values)==180 and np.all(np.isfinite(list(values.values())))
    wins = []
    for split in ('id','ood'):
        counts = []
        for prefix in ('lds_', 'lorenz_', 'lv_'):
            pairs = [(c,s) for c,s,m,z in values if m=='Deep' and z==split and c.startswith(prefix)]
            assert len(pairs)==15
            counts.append(sum(values[c,s,'Deep',split]<values[c,s,'DMD',split] for c,s in pairs))
        wins.append(counts)
    assert list(map(sum,wins))==[28,4]
    fig = canvas('DynaDojo  ·  Где Deep OKHS точнее DMD',
                 'Число побед по MSE из 15 сравнений на систему   /   больше — лучше', 3.1)
    for col,(counts,title,color) in enumerate(zip(wins,['Внутри диапазона','Вне диапазона'],[OURS,ACCENT])):
        ax=fig.add_axes([.21+.405*col,.075,.354,.553])
        ax.set(xlim=(0,15),ylim=(2.5,-.5),xticks=[])
        ax.set_yticks(range(3), ['Линейная система','Лоренц','Лотка–Вольтерра'] if not col else ['']*3)
        ax.set_title(f'{title}   ·   {sum(counts)}/45', fontsize=11, weight='bold', color=color, loc='left')
        for i,v in enumerate(counts):
            ax.barh(i,15,height=.47,color='#EDF2F5')
            ax.barh(i,v,height=.47,color=color)
            ax.text(v+.28,i,str(v),va='center',color=color,weight='bold')
    save(fig,out,'dynadojo')


def mechanics(primary,out):
    fig=canvas('Hamiltonian Dynamics Suite  ·  Два маятника',
               'Медиана MSE за весь прогноз   /   меньше — лучше   /   логарифмическая шкала',3.65)
    ax=fig.add_axes([.295,.13,.665,.57])
    ax.set_xscale('log')
    ax.set(xlim=(.05,3e6),ylim=(3.5,-.5))
    ticks=[.1,1,10,100,1000,10000,100000,1000000]
    ax.set_xticks(ticks,['0,1','1','10','100','1 тыс.','10 тыс.','100 тыс.','1 млн'])
    ax.minorticks_off()
    ax.grid(axis='x',color=GRID)
    ax.set_yticks(range(4),['Обычный  ·  50 шагов','Обычный  ·  200 шагов',
                           'Двойной  ·  50 шагов','Двойной  ·  200 шагов'])
    for i,(case,h) in enumerate([('pendulum',50),('pendulum',200),('double',50),('double',200)]):
        for m,label,color,marker,off in [('Deep','Deep OKHS',OURS,'o',-.12),('DMD','DMD',OTHER,'s',.12)]:
            x=primary['ham',case,str(h),m,'mse']['median']
            v=float(x)
            ax.scatter(v,i+off,s=63,color=color,marker=marker,label=label if not i else None,zorder=3)
            right= v<1e5
            text=fmt(v,3 if v<10 else (2 if v<100 else 0))
            ax.annotate(text,(v,i+off),xytext=(7 if right else -7,4 if m=='Deep' else -4),
                        ha='left' if right else 'right',va='center',textcoords='offset points',
                        color=color,fontsize=10,weight='bold',
                        bbox=dict(facecolor='white',edgecolor='none',pad=.2))
    ax.axhline(1.5,color=GRID)
    fig.legend(loc='upper left',bbox_to_anchor=(.015,.821),ncol=2,handletextpad=.22)
    save(fig,out,'hamiltonian')


def ett(data,out):
    fig=canvas('ETT  ·  Ошибка по мере удлинения прогноза',
               'Средняя MSE по семи сигналам   /   меньше — лучше   /   справа логарифмическая шкала',3.95)
    values={(r['dataset'],int(r['horizon']),r['model']):float(r['mse']) for r in data}
    for i,name in enumerate(('ETTh1','ETTh2')):
        ax=fig.add_axes([.063+.527*i,.145,.377,.493])
        ax.grid(axis='y',color=GRID)
        ax.set_title(name,loc='left',fontsize=11,weight='bold',pad=6)
        horizons=[96,192,336,720]
        ax.set_xticks(range(4),[f'{h} ч' for h in horizons])
        ax.set_xlim(-.16,3.19)
        if i:
            ax.set_yscale('log')
            ax.set_ylim(.19,1e7)
            ax.set_yticks([.5,3,100,1e4,1e6],['0,5','3','100','10 тыс.','1 млн'])
            ax.minorticks_off()
        else:
            ax.set_ylim(.25,3.3)
            ax.set_yticks([.5,1,1.5,2,2.5,3])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos:fmt(v,1)))
        for model,label,color,mark in [('Deep OKHS','Deep OKHS',OURS,'o'),('DMD','DMD',OTHER,'s'),
                                       ('daily','Повтор суток',ACCENT,'^')]:
            v=[values[name,h,model] for h in horizons]
            ax.plot(range(4),v,marker=mark,color=color,lw=2.3,ms=6,label=label if not i else None)
            if model=='Deep OKHS':
                ax.annotate(fmt(v[-1],0 if i else 3),(3,v[-1]),(-9,0),color=OURS,
                            weight='bold',ha='right',va='center',textcoords='offset points')
    fig.legend(ncol=3,loc='upper left',bbox_to_anchor=(.015,.837),handlelength=1.8)
    save(fig,out,'ett')


def generate(root,out):
    out.mkdir(parents=True,exist_ok=True)
    primary={(r['task'],r['case'],r['h'],r['method'],r['metric']):r
             for r in read(root/'primary/summary.csv') if r['split']=='test'}
    bars(out,'odebench','ODEBench  ·  Перенос на новый старт',
         'Число систем с R² > 0,9 из 63   /   чистые данные   /   больше — лучше',
         [(label,float(primary['ode','all','149',name,'success']['median']))
          for name,label in [('Deep','Deep OKHS'),('linear','Линейная со сдвигом'),('DMD','DMD'),
                             ('EDMD','EDMD'),('SINDy','SINDy')]],0,True)
    dojo(read(root/'primary/dojo.csv'),out)
    mechanics(primary,out)
    bars(out,'neurobench','NeuroBench  ·  Mackey–Glass',
         'Средняя sMAPE, %   /   750 шагов, 30 окон   /   меньше — лучше',
         [(label,float(primary['mg','all','750',name,'smape']['mean']))
          for name,label in [('ESN','ESN'),('LSTM','LSTM'),('mean','Среднее истории'),
                             ('direct','Deep OKHS · прямой'),('Deep','Deep OKHS · пошаговый')]],2,False)
    dysts={r['model']:float(r['median']) for r in read(root/'benchmarks/summary.csv')
           if r['group']=='all' and r['horizon']=='200' and r['n']=='133'}
    bars(out,'dysts','dysts  ·  Продолжение хаотической траектории',
         'Медиана sMAPE, %   /   200 шагов, 133 системы   /   меньше — лучше',
         [(label,dysts[name]) for name,label in [('joint','Deep OKHS'),('DMD','DMD'),('EDMD','EDMD'),
          ('VAR','VAR'),('NBEATSModel','N-BEATS'),('NHiTSModel','N-HiTS')]],2,False)
    laser={r['model']:float(r['nmse']) for r in read(root/'benchmarks/laser.csv')
           if r['selected']=='True' or r['input']=='scalar'}
    bars(out,'santafe','Santa Fe A  ·  Измерения лазера',
         'NMSE   /   100 шагов, один тестовый отрезок   /   меньше — лучше',
         [(label,laser[name]) for name,label in [('joint','Deep OKHS'),('DMD','DMD'),('EDMD','EDMD'),
          ('VAR','Авторегрессия'),('mean','Среднее истории'),('last','Последнее значение')]],5,False)
    names={'118':'ES-RNN','sNaive':'Повтор суток','Naive':'Последнее значение'}
    bars(out,'m4','M4 Hourly  ·  Прогноз на двое суток',
         'OWA   /   414 рядов, Naive2 = 1   /   меньше — лучше',
         [(names.get(r['model'],r['model']),float(r['owa'])) for r in read(root/'external/m4.csv')],3,False)
    ett(read(root/'external/ett.csv'),out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'results')
    parser.add_argument('--out',type=Path,default=ROOT/'reports/figures/benchmarks')
    args=parser.parse_args()
    generate(args.source,args.out)
